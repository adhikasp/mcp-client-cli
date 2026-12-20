"""Keyless Streamable HTTP MCP example for Battle Training in mcp-client-cli.

This module demonstrates how to configure and query the public, keyless
``https://api.battle.training/mcp`` Streamable HTTP MCP server using the same
``mcp-server-config.json`` schema consumed by ``mcp-client-cli``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("mcp-server-config.json")
DEFAULT_SERVER_NAME = "battle_training"
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
DEFAULT_TIMEOUT_SECONDS = 20.0


@dataclass(frozen=True)
class RemoteMCPServerSettings:
    """Validated remote Streamable HTTP server settings."""

    name: str
    url: str
    transport: str = "streamable-http"
    enabled: bool = True
    exclude_tools: tuple[str, ...] = ()
    requires_confirmation: tuple[str, ...] = ()


def load_battle_training_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
    server_name: str = DEFAULT_SERVER_NAME,
) -> RemoteMCPServerSettings:
    """Load and validate the Battle Training MCP entry from mcp-server-config.json.

    When ``mcp_client_cli`` is installed, this delegates validation to
    ``mcp_client_cli.config.ServerConfig.from_dict`` so the example stays in
    sync with the CLI's native configuration parser.
    """
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    servers = raw.get("mcpServers")
    if not isinstance(servers, dict) or server_name not in servers:
        raise ValueError(f"Server '{server_name}' not found in {config_path}")

    entry = servers[server_name]
    if not isinstance(entry, dict):
        raise TypeError(f"Server '{server_name}' configuration must be a JSON object")

    try:
        from mcp_client_cli.config import ServerConfig

        parsed = ServerConfig.from_dict(entry, name=server_name)
        if parsed.transport != "streamable-http" or not parsed.url:
            raise ValueError(f"{server_name}: expected a streamable-http server with a URL")
        return RemoteMCPServerSettings(
            name=server_name,
            url=parsed.url,
            transport=parsed.transport,
            enabled=parsed.enabled,
            exclude_tools=tuple(parsed.exclude_tools),
            requires_confirmation=tuple(parsed.requires_confirmation),
        )
    except ImportError:
        url = entry.get("url")
        transport = entry.get("transport", "streamable-http")
        if transport != "streamable-http":
            raise ValueError(f"{server_name}: expected transport 'streamable-http', got {transport!r}")
        if not isinstance(url, str) or not url:
            raise ValueError(f"{server_name}: streamable-http requires a non-empty URL")
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"{server_name}: invalid HTTP(S) URL: {url!r}")
        return RemoteMCPServerSettings(
            name=server_name,
            url=url,
            transport=transport,
            enabled=bool(entry.get("enabled", True)),
            exclude_tools=tuple(entry.get("exclude_tools") or ()),
            requires_confirmation=tuple(entry.get("requires_confirmation") or ()),
        )


def parse_streamable_http_payload(content_type: str, raw_body: str) -> dict[str, Any]:
    """Parse either a JSON or Server-Sent Events (SSE) MCP response body."""
    if "text/event-stream" in content_type.lower():
        data_lines: list[str] = []
        for line in raw_body.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    data_lines.append(payload)
        if not data_lines:
            raise ValueError("Empty SSE response from MCP server")
        return json.loads(data_lines[-1])
    if not raw_body.strip():
        raise ValueError("Empty JSON response from MCP server")
    return json.loads(raw_body)


class BattleTrainingMCPClient:
    """Minimal keyless Streamable HTTP MCP client using Python's standard library."""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        protocol_version: str = DEFAULT_PROTOCOL_VERSION,
        client_name: str = "mcp-client-cli-battle-training",
        client_version: str = "1.0.0",
    ) -> None:
        self.url = url
        self.timeout = timeout
        self.protocol_version = protocol_version
        self.client_name = client_name
        self.client_version = client_version
        self.session_id: str | None = None
        self._next_id = 1

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            body["params"] = params

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": f"{self.client_name}/{self.client_version}",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        request = Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                sid = response.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
                content_type = response.headers.get("Content-Type", "application/json")
                raw_text = response.read().decode("utf-8", errors="replace")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError(f"MCP HTTP error {exc.code} for {method}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"MCP connection error for {method}: {exc.reason}") from exc

        parsed = parse_streamable_http_payload(content_type, raw_text)
        if "error" in parsed:
            raise RuntimeError(f"MCP JSON-RPC error for {method}: {parsed['error']}")
        result = parsed.get("result")
        if not isinstance(result, dict):
            raise TypeError(f"Unexpected MCP response for {method}: missing 'result'")
        return result

    def initialize(self) -> dict[str, Any]:
        """Perform the MCP initialize handshake."""
        return self._rpc(
            "initialize",
            {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": self.client_name, "version": self.client_version},
            },
        )

    def list_tools(self) -> list[dict[str, Any]]:
        """Return all tools advertised by the remote MCP server."""
        result = self._rpc("tools/list", {})
        tools = result.get("tools", [])
        if not isinstance(tools, list):
            raise TypeError("Invalid tools/list response: 'tools' is not a list")
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a remote MCP tool by name."""
        return self._rpc("tools/call", {"name": name, "arguments": arguments or {}})

    def get_ladder(self) -> dict[str, Any]:
        """Fetch and decode the public Battle Training ladder via ``get_ladder``."""
        result = self.call_tool("get_ladder", {})
        content = result.get("content", [])
        if not content or not isinstance(content, list):
            raise RuntimeError("Empty content returned by get_ladder")
        text = content[0].get("text", "")
        return json.loads(text)


def format_ladder_summary(ladder: dict[str, Any], limit: int = 5) -> str:
    """Format the top ladder entries into a readable table."""
    entries = ladder.get("entries", [])[: max(limit, 0)]
    if not entries:
        return "No ladder entries returned."
    lines = ["Rank | Bot | Version | Handle"]
    lines.append("---- | --- | ------- | ------")
    for entry in entries:
        lines.append(
            f"{entry.get('rank', '-')} | "
            f"{entry.get('bot', '-')} | "
            f"{entry.get('version', '-')} | "
            f"{entry.get('handle', '-')}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for verifying the Battle Training Streamable HTTP server."""
    parser = argparse.ArgumentParser(
        description="Verify keyless Streamable HTTP connectivity to Battle Training MCP.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to mcp-server-config.json",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="Print all discovered tool names",
    )
    parser.add_argument(
        "--ladder",
        action="store_true",
        help="Fetch and display the public Battle Training ladder",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of ladder entries to display (default: 5)",
    )
    args = parser.parse_args(argv)

    settings = load_battle_training_config(args.config)
    client = BattleTrainingMCPClient(settings.url)
    init_info = client.initialize()
    server_info = init_info.get("serverInfo", {})
    print(f"Connected to {server_info.get('name', settings.name)} ({settings.url})")

    show_all = not args.list_tools and not args.ladder
    if args.list_tools or show_all:
        tools = client.list_tools()
        print(f"Discovered {len(tools)} tools:")
        for tool in tools:
            print(f"  - {tool.get('name')}")

    if args.ladder or show_all:
        ladder = client.get_ladder()
        print("\nTop Ladder Entries:")
        print(format_ladder_summary(ladder, limit=args.limit))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
