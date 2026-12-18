"""Black-box coverage for both remote transports using authenticated loopback fixtures."""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
from threading import Thread
import time

from mcp.server.mcpserver import MCPServer
import uvicorn

from smoke_installed import Model


TOKEN = "Bearer synthetic-mcp-test"
WRONG_TOKEN = "Bearer synthetic-never-print-this"


@contextmanager
def remote(transport):
    server = MCPServer("remote-fixture")

    @server.tool()
    def smoke_echo(value: str) -> str:
        """Echo the synthetic smoke-test value."""
        return value

    app = server.sse_app() if transport == "sse" else server.streamable_http_app()
    path = "/sse" if transport == "sse" else "/mcp"

    async def authenticated(scope, receive, send):
        if scope["type"] == "http" and dict(scope["headers"]).get(b"authorization") != TOKEN.encode():
            await send({"type": "http.response.start", "status": 401, "headers": []})
            await send({"type": "http.response.body", "body": b"Not authorized"})
            return
        await app(scope, receive, send)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        uv = uvicorn.Server(uvicorn.Config(authenticated, log_level="error", lifespan="on"))
        thread = Thread(target=uv.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 12
            while not uv.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Loopback MCP server did not start")
                time.sleep(0.025)
            yield f"http://127.0.0.1:{port}{path}"
        finally:
            uv.should_exit = True
            thread.join(timeout=12)
            assert not thread.is_alive(), "Remote server hung during shutdown"


def main():
    exe = shutil.which("llm", path=sysconfig.get_path("scripts"))
    assert exe, "The wheel must be installed."
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Model) as model:
        root = Path(tmp)
        worker = Thread(target=model.serve_forever, daemon=True)
        worker.start()
        env = {
            k: v for k, v in os.environ.items()
            if k.lower() not in {"http_proxy", "https_proxy", "all_proxy", "no_proxy", "pythonpath"}
            and not any(k.startswith(prefix) for prefix in ("OPENAI_", "ANTHROPIC_", "LANGSMITH_", "LANGCHAIN_"))
        }
        env.update(HOME=tmp, USERPROFILE=tmp, NO_PROXY="127.0.0.1,localhost", PYTHONUTF8="1",
                   LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
        config = {"llm": {"provider": "openai", "model": "gpt-4o-mini", "api_key": "synthetic-model-key",
                          "base_url": f"http://127.0.0.1:{model.server_port}/v1"}}

        def run(*args, expected, success=True):
            proc = subprocess.run([exe, *args], input="", capture_output=True, encoding="utf-8",
                                  cwd=root, env=env, timeout=30)
            combined = proc.stdout + proc.stderr
            assert TOKEN not in combined and WRONG_TOKEN not in combined, "Auth header was logged"
            assert ((proc.returncode == 0) == success and expected in combined), (
                f"{args}: exit {proc.returncode}\n" + combined
            )
            assert "cancel scope" not in proc.stderr
            print("PASS:", " ".join(args), expected, flush=True)

        try:
            for transport in ("streamable-http", "sse"):
                with remote(transport) as url:
                    # URLs default to Streamable HTTP; legacy SSE is explicit.
                    endpoint = {"url": url, "headers": {"Authorization": TOKEN}}
                    if transport == "sse":
                        endpoint["transport"] = "sse"
                    config["mcpServers"] = {transport: endpoint}
                    path = root / "mcp-server-config.json"
                    path.write_text(json.dumps(config), encoding="utf-8")
                    run("--list-tools", expected="smoke_echo")
                    run("--text-only", "tool", expected="smoke-ok: tool")
                    endpoint["headers"]["Authorization"] = WRONG_TOKEN
                    path.write_text(json.dumps(config), encoding="utf-8")
                    run("--list-tools", expected="Could not list tools from MCP server", success=False)
            assert not (root / ".llm" / "mcp-tools").exists(), "Remote catalog was cached to disk"
        finally:
            model.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
