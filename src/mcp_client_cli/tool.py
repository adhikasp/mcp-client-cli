"""MCP tool discovery and invocation for the LangChain agent."""

import asyncio
from contextlib import AsyncExitStack
from typing import Any, Literal

import httpx2

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, Field, PrivateAttr
from pydantic_core import to_json

from .storage import get_cached_tools, save_tools_cache


class RemoteServerParameters(BaseModel):
    transport: Literal["streamable-http", "sse"]
    url: str = Field(repr=False)
    headers: dict[str, str] = Field(default_factory=dict, repr=False)


ServerParameters = StdioServerParameters | RemoteServerParameters


def _safe_connection_error(error: Exception) -> str:
    """Do not echo remote headers, URL, request bodies, or exception text."""
    if isinstance(error, BaseExceptionGroup):
        return ", ".join(dict.fromkeys(_safe_connection_error(e) for e in error.exceptions))
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return f"HTTP {status}"
    if isinstance(error, TimeoutError):
        return "connection timed out"
    return type(error).__name__


class McpServerConfig(BaseModel):
    server_name: str
    server_param: ServerParameters
    exclude_tools: list[str] = Field(default_factory=list)


class McpToolkit(BaseToolkit):
    name: str
    server_param: ServerParameters
    exclude_tools: list[str] = Field(default_factory=list)
    _tools: list[BaseTool] = PrivateAttr(default_factory=list)
    _owner: asyncio.Task | None = PrivateAttr(default=None)
    _ready: asyncio.Future | None = PrivateAttr(default=None)
    _done: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)

    async def _own_session(self, ready: asyncio.Future) -> None:
        # AnyIO cancel scopes belong to the task that entered them. This task
        # owns both context managers for the entire lifetime of the subprocess.
        try:
            async with AsyncExitStack() as stack:
                params = self.server_param
                if isinstance(params, StdioServerParameters):
                    transport = stdio_client(params)
                elif params.transport == "sse":
                    transport = sse_client(params.url, headers=params.headers)
                else:
                    http = await stack.enter_async_context(
                        httpx2.AsyncClient(headers=params.headers, timeout=httpx2.Timeout(60, connect=10))
                    )
                    transport = streamable_http_client(params.url, http_client=http)
                read, write = await stack.enter_async_context(transport)
                session = await stack.enter_async_context(ClientSession(read, write, read_timeout_seconds=60.0))
                await session.initialize()
                if not ready.done():
                    ready.set_result(session)
                await self._done.wait()
        except asyncio.CancelledError:
            if not ready.done():
                ready.cancel()
            raise
        except Exception as error:
            if not ready.done():
                ready.set_exception(error)
            else:
                raise

    async def _start_session(self) -> ClientSession:
        async with self._lock:
            if self._owner is None:
                self._ready = asyncio.get_running_loop().create_future()
                # If the caller is cancelled before cleanup, still retrieve the
                # future's exception to avoid an unhandled-future warning.
                self._ready.add_done_callback(lambda f: None if f.cancelled() else f.exception())
                self._owner = asyncio.create_task(self._own_session(self._ready))
            ready = self._ready
        assert ready is not None
        return await asyncio.wait_for(asyncio.shield(ready), timeout=65)

    async def initialize(self, force_refresh: bool = False) -> None:
        params = self.server_param
        # Remote capabilities may depend on credentials. Avoid putting their
        # endpoint or returned catalog into the shared on-disk stdio cache.
        use_cache = isinstance(params, StdioServerParameters)
        cached = get_cached_tools(params) if use_cache and not force_refresh else None
        if cached is None:
            try:
                session = await self._start_session()
                page = await session.list_tools()
                cached = list(page.tools)
                cursors = set()
                while page.next_cursor:
                    if page.next_cursor in cursors:
                        raise RuntimeError("Server returned a repeated tools cursor.")
                    cursors.add(page.next_cursor)
                    page = await session.list_tools(params=types.PaginatedRequestParams(cursor=page.next_cursor))
                    cached.extend(page.tools)
                if use_cache:
                    save_tools_cache(params, cached)
            except Exception as error:
                detail = str(error) if use_cache else _safe_connection_error(error)
                raise RuntimeError(f"Could not list tools from MCP server {self.name!r}: {detail}") from None
        self._tools = [
            McpTool(
                name=schema.name,
                description=schema.description or schema.name,
                args_schema=schema.input_schema,
                toolkit=self,
                toolkit_name=self.name,
            )
            for schema in cached if schema.name not in self.exclude_tools
        ]

    def _error_detail(self, error: Exception) -> str:
        return str(error) if isinstance(self.server_param, StdioServerParameters) else _safe_connection_error(error)

    async def list_prompts(self) -> list[types.Prompt]:
        """List the prompts of the server. Servers without prompt support have none."""
        try:
            session = await self._start_session()
            capabilities = session.server_capabilities
            if capabilities is None or capabilities.prompts is None:
                return []
            page = await session.list_prompts()
            prompts = list(page.prompts)
            cursors = set()
            while page.next_cursor:
                if page.next_cursor in cursors:
                    raise RuntimeError("Server returned a repeated prompts cursor.")
                cursors.add(page.next_cursor)
                page = await session.list_prompts(params=types.PaginatedRequestParams(cursor=page.next_cursor))
                prompts.extend(page.prompts)
            return prompts
        except Exception as error:
            raise RuntimeError(
                f"Could not list prompts from MCP server {self.name!r}: {self._error_detail(error)}"
            ) from None

    async def get_prompt(self, name: str, arguments: dict[str, str]) -> list[BaseMessage]:
        """Get a prompt from the server as LangChain messages."""
        try:
            session = await self._start_session()
            result = await session.get_prompt(name, arguments=arguments)
        except Exception as error:
            raise RuntimeError(
                f"Could not get prompt {name!r} from MCP server {self.name!r}: {self._error_detail(error)}"
            ) from None
        return [_prompt_message(message) for message in result.messages]

    async def close(self) -> None:
        if self._owner is not None:
            self._done.set()
            if self._ready is not None and not self._ready.done():
                self._owner.cancel()
            await asyncio.gather(self._owner, return_exceptions=True)
            self._owner = self._ready = None
            self._done.clear()

    def get_tools(self) -> list[BaseTool]:
        return self._tools


def _prompt_message(message: types.PromptMessage) -> BaseMessage:
    content = message.content
    if isinstance(content, types.TextContent):
        value = content.text
    elif isinstance(content, types.EmbeddedResource) and isinstance(content.resource, types.TextResourceContents):
        value = content.resource.text
    elif isinstance(content, types.ImageContent):
        value = [{"type": "image_url", "image_url": {"url": f"data:{content.mime_type};base64,{content.data}"}}]
    else:
        raise ValueError(f"Prompt content of type {content.type!r} is not supported.")
    return AIMessage(content=value) if message.role == "assistant" else HumanMessage(content=value)


class McpTool(BaseTool):
    toolkit_name: str
    args_schema: dict[str, Any]
    toolkit: McpToolkit
    handle_tool_error: bool = True

    def _run(self, **kwargs):
        raise NotImplementedError("Only async operations are supported")

    async def _arun(self, **kwargs):
        try:
            session = await self.toolkit._start_session()
            result = await session.call_tool(self.name, arguments=kwargs)
        except Exception as error:
            detail = (
                _safe_connection_error(error)
                if isinstance(self.toolkit.server_param, RemoteServerParameters)
                else str(error)
            )
            raise ToolException(f"{self.toolkit_name}/{self.name} failed: {detail}") from None
        content = to_json(result.content).decode()
        if result.is_error:
            raise ToolException(content)
        return content


async def convert_mcp_to_langchain_tools(server_config: McpServerConfig, force_refresh: bool = False) -> McpToolkit:
    toolkit = McpToolkit(
        name=server_config.server_name,
        server_param=server_config.server_param,
        exclude_tools=server_config.exclude_tools,
    )
    try:
        await toolkit.initialize(force_refresh=force_refresh)
    except BaseException:
        await toolkit.close()
        raise
    return toolkit
