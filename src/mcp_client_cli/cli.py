#!/usr/bin/env python3

"""
Simple llm CLI that acts as MCP client.
"""

import argparse
import asyncio
import base64
from datetime import datetime
from importlib.metadata import version
import json
import re
import sys
import uuid

import filetype
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from mcp import StdioServerParameters, types
from rich.console import Console
from rich.markup import escape
from rich.prompt import Confirm
from rich.table import Table

from .config import AppConfig
from .const import SQLITE_DB
from .input import get_clipboard_content
from .memory import SqliteStore, get_memories, save_memory
from .output import OutputHandler
from .prompt import prompt_templates
from .storage import ConversationManager
from .tool import McpServerConfig, McpToolkit, McpTool, RemoteServerParameters


async def run() -> None:
    """Run the LLM agent."""
    args = setup_argument_parser()
    if args.list_prompts:
        await handle_list_prompts()
        return
    if args.show_memories:
        await handle_show_memories()
        return

    app_config = AppConfig.load()
    if args.list_tools:
        await handle_list_tools(app_config, args)
        return

    if len(args.query) >= 2 and args.query[0] == 'p' and args.query[1] not in prompt_templates:
        messages = await load_mcp_prompt(server_configs(app_config), args.query[1], args.query[2:])
        args.query = []
        piped, continuing = parse_query(args)
        if piped.content:
            messages.insert(0, piped)
    else:
        query, continuing = parse_query(args)
        messages = [query] if query.content else []
    if not messages:
        raise ValueError("No prompt provided. Run llm --help for examples.")
    await handle_conversation(args, messages, continuing, app_config)


def setup_argument_parser() -> argparse.Namespace:
    """Setup and return the argument parser."""
    parser = argparse.ArgumentParser(
        description='Run LangChain agent with MCP tools',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  llm "What is the capital of France?"     Ask a simple question
  llm c "tell me more"                     Continue previous conversation
  llm p review                             Use a prompt template or MCP prompt
  cat file.txt | llm                       Process input from a file
  llm --list-tools                         Show available tools
  llm --list-prompts                       Show available prompt templates
  llm --no-confirmations "search web"      Run tools without confirmation
        """
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('mcp-client-cli')}")
    parser.add_argument('query', nargs='*', default=[],
                       help='The query to process (default: read from stdin). '
                            'Special prefixes:\n'
                            '  c: Continue previous conversation\n'
                            '  p: Use prompt template or MCP prompt')
    parser.add_argument('--list-tools', action='store_true',
                       help='List all available LLM tools')
    parser.add_argument('--list-prompts', action='store_true',
                       help='List all available prompts')
    parser.add_argument('--no-confirmations', action='store_true',
                       help='Bypass tool confirmation requirements')
    parser.add_argument('--force-refresh', action='store_true',
                       help='Force refresh of tools capabilities')
    parser.add_argument('--text-only', action='store_true',
                       help='Print output as raw text instead of parsing markdown')
    parser.add_argument('--no-tools', action='store_true',
                       help='Do not add any tools')
    parser.add_argument('--no-intermediates', action='store_true',
                       help='Only print the final message')
    parser.add_argument('--show-memories', action='store_true',
                       help='Show user memories')
    parser.add_argument('--model',
                       help='Override the model specified in config')
    return parser.parse_args()

async def handle_list_tools(app_config: AppConfig, args: argparse.Namespace) -> None:
    """Handle the --list-tools command."""
    toolkits, tools = await load_tools(server_configs(app_config), args.no_tools, args.force_refresh)
    try:
        console = Console()
        table = Table(title="Available LLM Tools")
        table.add_column("Toolkit", style="cyan")
        table.add_column("Tool Name", style="cyan")
        table.add_column("Description", style="green")
        for tool in tools:
            if isinstance(tool, McpTool):
                table.add_row(tool.toolkit_name, tool.name, tool.description)
        console.print(table)
    finally:
        await close_toolkits(toolkits)


async def handle_show_memories() -> None:
    """Handle the --show-memories command."""
    store = SqliteStore(SQLITE_DB)
    memories = await get_memories(store)
    console = Console()
    if not memories:
        console.print("No saved memories.")
        return
    table = Table(title="My LLM Memories")
    table.add_column("Memory")
    for memory in memories:
        table.add_row(memory)
    console.print(table)

async def handle_list_prompts() -> None:
    """Handle the --list-prompts command."""
    console = Console()
    table = Table(title="Available Prompt Templates")
    table.add_column("Name", style="cyan")
    table.add_column("Template")
    table.add_column("Arguments")
    
    for name, template in prompt_templates.items():
        table.add_row(name, template, ", ".join(re.findall(r'\{(\w+)\}', template)))
        
    console.print(table)

    try:
        app_config = AppConfig.load()
    except FileNotFoundError:
        return  # The built-in templates need no configuration.
    toolkits, prompts = await load_prompts(server_configs(app_config))
    await close_toolkits(toolkits)
    if not prompts:
        return
    table = Table(title="Available MCP Prompts")
    table.add_column("MCP Server", style="cyan")
    table.add_column("Name", style="cyan")
    table.add_column("Description", style="green")
    table.add_column("Arguments")
    for toolkit, prompt in prompts:
        arguments = ", ".join(a.name if a.required else f"{a.name} (optional)" for a in prompt.arguments or [])
        table.add_row(*map(escape, (toolkit.name, prompt.name, prompt.description or "", arguments)))
    console.print(table)


async def load_prompts(configs: list[McpServerConfig]) -> tuple[list[McpToolkit], list[tuple[McpToolkit, types.Prompt]]]:
    """Connect to the servers and list their prompts. The caller closes the toolkits."""
    toolkits = [McpToolkit(name=c.server_name, server_param=c.server_param) for c in configs]
    try:
        async with asyncio.TaskGroup() as tasks:
            results = [tasks.create_task(toolkit.list_prompts()) for toolkit in toolkits]
        return toolkits, [(t, prompt) for t, result in zip(toolkits, results) for prompt in result.result()]
    except BaseException:
        await close_toolkits(toolkits)
        raise


async def load_mcp_prompt(configs: list[McpServerConfig], name: str, values: list[str]) -> list[BaseMessage]:
    """Find a prompt by name and get its messages from the MCP server."""
    toolkits, prompts = await load_prompts(configs)
    try:
        matches = [(toolkit, prompt) for toolkit, prompt in prompts if prompt.name == name]
        if not matches:
            available = ", ".join([*prompt_templates, *(prompt.name for _, prompt in prompts)])
            raise ValueError(f"Prompt {name!r} not found. Available prompts: {available}")
        if len(matches) > 1:
            servers = ", ".join(toolkit.name for toolkit, _ in matches)
            raise ValueError(f"Prompt {name!r} is ambiguous, these MCP servers all provide it: {servers}")
        toolkit, prompt = matches[0]
        return await toolkit.get_prompt(name, prompt_arguments(prompt, values))
    finally:
        await close_toolkits(toolkits)


def prompt_arguments(prompt: types.Prompt, values: list[str]) -> dict[str, str]:
    """Match name=value and positional values to the arguments of an MCP prompt."""
    names = [argument.name for argument in prompt.arguments or []]
    arguments, positional = {}, []
    for value in values:
        key, separator, rest = value.partition("=")
        if separator and key in names:
            arguments[key] = rest
        else:
            positional.append(value)
    free = [name for name in names if name not in arguments]
    if len(positional) > len(free):
        raise ValueError(f"Too many arguments for prompt {prompt.name!r}. It takes: {', '.join(names) or 'none'}")
    arguments.update(zip(free, positional))
    missing = [a.name for a in prompt.arguments or [] if a.required and a.name not in arguments]
    if missing:
        raise ValueError(f"Missing arguments for prompt {prompt.name!r}: {', '.join(missing)}")
    return arguments

def server_configs(config: AppConfig) -> list[McpServerConfig]:
    return [
        McpServerConfig(
            server_name=name,
            server_param=(
                StdioServerParameters(command=server.command, args=server.args, env=server.env or None)
                if server.transport == "stdio"
                else RemoteServerParameters(
                    transport=server.transport, url=server.url, headers=server.headers
                )
            ),
            exclude_tools=server.exclude_tools or [],
        )
        for name, server in config.get_enabled_servers().items()
    ]


async def close_toolkits(toolkits: list[McpToolkit]) -> None:
    await asyncio.gather(*(toolkit.close() for toolkit in toolkits))


async def load_tools(configs: list[McpServerConfig], no_tools: bool, force_refresh: bool) -> tuple[list, list]:
    if no_tools:
        return [], []

    toolkits = [
        McpToolkit(name=c.server_name, server_param=c.server_param, exclude_tools=c.exclude_tools)
        for c in configs
    ]
    try:
        async with asyncio.TaskGroup() as tasks:
            for toolkit in toolkits:
                tasks.create_task(toolkit.initialize(force_refresh=force_refresh))
        tools = [save_memory, *(tool for toolkit in toolkits for tool in toolkit.get_tools())]
        names = set()
        for tool in tools:
            if tool.name in names:
                raise ValueError(f"Duplicate tool name {tool.name!r}; use exclude_tools to resolve the conflict.")
            names.add(tool.name)
        return toolkits, tools
    except BaseException:
        await close_toolkits(toolkits)
        raise


def approval_middleware(protected: set[str], output: OutputHandler):
    """Check each selected tool before dispatch, including parallel tool calls."""
    lock = asyncio.Lock()

    @wrap_tool_call
    async def approve(request, handler):
        name = request.tool_call["name"]
        if name in protected:
            async with lock:
                if not sys.stdin.isatty():
                    approved = False
                else:
                    output.stop()
                    try:
                        console = Console(stderr=True)
                        console.print(
                            f"Tool {name}: {json.dumps(request.tool_call['args'], ensure_ascii=False)}",
                            markup=False,
                            highlight=False,
                        )
                        approved = Confirm.ask("Allow this call?", default=False, console=console)
                    except (EOFError, KeyboardInterrupt):
                        approved = False
                    finally:
                        output.start()
                if not approved:
                    return ToolMessage(
                        content=f"Tool {name} denied: user approval was not granted.",
                        tool_call_id=request.tool_call["id"],
                        status="error",
                    )
        return await handler(request)

    return approve


async def handle_conversation(
    args: argparse.Namespace, messages: list[BaseMessage], continuing: bool, app_config: AppConfig
) -> None:
    """Run the agent. Model errors fail the process without overwriting the last conversation."""
    llm = app_config.llm
    kwargs = {"temperature": llm.temperature}
    if llm.api_key:
        kwargs["api_key"] = llm.api_key
    if llm.base_url:
        kwargs["base_url"] = llm.base_url
    if llm.provider == "openai":
        kwargs["default_headers"] = {
            "X-Title": "mcp-client-cli",
            "HTTP-Referer": "https://github.com/adhikasp/mcp-client-cli",
        }
        # Custom endpoints, including OpenRouter and local servers, use Chat Completions.
        if llm.base_url:
            kwargs["use_responses_api"] = False
    model = init_chat_model(model=args.model or llm.model, model_provider=llm.provider, **kwargs)

    toolkits, tools = await load_tools(server_configs(app_config), args.no_tools, args.force_refresh)
    try:
        manager = ConversationManager(SQLITE_DB)
        store = SqliteStore(SQLITE_DB)
        memories = await get_memories(store)
        prompt = app_config.system_prompt.replace("{today_datetime}", datetime.now().isoformat())
        prompt = prompt.replace("{memories}", "\n".join(f"- {memory}" for memory in memories) or "No saved memories.")
        output = OutputHandler(text_only=args.text_only, only_last_message=args.no_intermediates)
        protected = set(app_config.tools_requires_confirmation)
        middleware = [approval_middleware(protected, output)] if protected and not args.no_confirmations else []
        thread_id = await manager.get_last_id() if continuing else uuid.uuid4().hex

        async with AsyncSqliteSaver.from_conn_string(str(SQLITE_DB)) as checkpointer:
            agent = create_agent(
                model, tools, system_prompt=prompt, checkpointer=checkpointer, store=store, middleware=middleware,
            )
            output.start()
            try:
                async for chunk in agent.astream(
                    {"messages": messages},
                    stream_mode=["messages", "values"],
                    config={"configurable": {"thread_id": thread_id, "user_id": "myself"}, "recursion_limit": 100},
                ):
                    output.update(chunk)
            finally:
                output.finish()
        await manager.save_id(thread_id)
    finally:
        await close_toolkits(toolkits)


def parse_query(args: argparse.Namespace) -> tuple[HumanMessage, bool]:
    """
    Parse the query from command line arguments.
    Returns a tuple of (HumanMessage, is_conversation_continuation).
    """
    query_parts = list(args.query)
    stdin_content = ""
    stdin_image = None
    is_continuation = False

    # Handle clipboard content if requested
    if query_parts and query_parts[0] == 'cb':
        # Remove 'cb' from query parts
        query_parts = query_parts[1:]
        # Try to get content from clipboard
        clipboard_result = get_clipboard_content()
        if clipboard_result:
            content, mime_type = clipboard_result
            if mime_type:  # It's an image
                stdin_image = base64.b64encode(content).decode('utf-8')
            else:  # It's text
                stdin_content = content
        else:
            print("No content found in clipboard")
            raise Exception("Clipboard is empty")
    # Check if there's input from pipe
    elif not sys.stdin.isatty():
        stdin_data = sys.stdin.buffer.read()
        # Try to detect if it's an image
        image_type = filetype.guess_mime(stdin_data) if stdin_data else None
        if image_type and image_type.startswith("image/"):
            # It's an image, encode it as base64
            stdin_image = base64.b64encode(stdin_data).decode('utf-8')
            mime_type = image_type
        else:
            # It's text
            stdin_content = stdin_data.decode('utf-8').strip()

    # Process the query text
    query_text = ""
    if query_parts:
        if query_parts[0] == 'c':
            is_continuation = True
            query_text = ' '.join(query_parts[1:])
        elif query_parts[0] == 'p' and len(query_parts) >= 2:
            template_name = query_parts[1]
            template = prompt_templates[template_name]
            template_args = query_parts[2:]
            try:
                # Extract variable names from the template
                var_names = re.findall(r'\{(\w+)\}', template)
                # Create dict mapping parameter names to arguments
                template_vars = dict(zip(var_names, template_args))
                query_text = template.format(**template_vars)
            except KeyError as e:
                print(f"Error: Missing argument {e}")
                return HumanMessage(content=""), False
        else:
            query_text = ' '.join(query_parts)

    # Combine stdin content with query text if both exist
    if stdin_content and query_text:
        query_text = f"{stdin_content}\n\n{query_text}"
    elif stdin_content:
        query_text = stdin_content
    elif not query_text and not stdin_image:
        return HumanMessage(content=""), False

    # Create the message content
    if stdin_image:
        content = [
            {"type": "text", "text": query_text or "What do you see in this image?"},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{stdin_image}"}}
        ]
    else:
        content = query_text

    return HumanMessage(content=content), is_continuation

def main() -> int:
    """Entry point of the script."""
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        causes = error.exceptions if isinstance(error, ExceptionGroup) else (error,)
        for cause in causes:
            print(f"Error: {cause}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
