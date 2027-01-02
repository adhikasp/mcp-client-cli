import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

server = MCPServer("smoke")

@server.tool()
def smoke_echo(value: str) -> str:
    """Echo the synthetic smoke-test value."""
    assert "MCP_SMOKE_PRIVATE_PARENT_ONLY" not in os.environ
    if marker := os.getenv("MCP_SMOKE_CALLS"):
        with Path(marker).open("a", encoding="utf-8") as handle:
            handle.write("called\n")
    return value

@server.prompt()
def smoke_greet(name: str, tone: str = "calm") -> str:
    """Greet someone."""
    return f"greet {name} in a {tone} tone"

if __name__ == "__main__":
    server.run(transport="stdio")
