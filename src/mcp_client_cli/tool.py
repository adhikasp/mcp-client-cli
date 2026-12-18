"""MCP stdio tool discovery and invocation for the LangChain agent."""

import asyncio
from typing import Any

from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field, PrivateAttr
from pydantic_core import to_json

from .storage import get_cached_tools, save_tools_cache


class McpServerConfig(BaseModel):
    server_name: str
    server_param: StdioServerParameters
    exclude_tools: list[str] = Field(default_factory=list)


class McpToolkit(BaseToolkit):
    name: str
    server_param: StdioServerParameters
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
            async with stdio_client(self.server_param) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=60.0) as session:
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
        cached = None if force_refresh else get_cached_tools(self.server_param)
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
                save_tools_cache(self.server_param, cached)
            except Exception as error:
                raise RuntimeError(f"Could not list tools from MCP server {self.name!r}: {error}") from error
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
            raise ToolException(f"{self.toolkit_name}/{self.name} failed: {error}") from error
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
