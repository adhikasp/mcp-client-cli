"""Smoke-test the installed llm executable without real API keys or services."""
import json
import os
import argparse
from contextlib import closing
import base64
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

class Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/chat/completions", self.path
        messages = body["messages"]
        user_index = max(i for i, m in enumerate(messages) if m["role"] == "user")
        user = messages[user_index]["content"]
        if isinstance(user, list):
            assert any(x.get("type") == "image_url" for x in user)
            user = "image"
        if user == "simulate provider failure":
            self.send_error(400, "Synthetic failure")
            return
        tools = {x["function"]["name"] for x in body.get("tools", [])}
        tail = messages[user_index + 1:]
        tool_msg = next((m for m in tail if m["role"] == "tool"), None)
        wanted_tool = "smoke_echo" if user in {"tool", "deny"} else "save_memory" if user in {"remember", "remember again"} else None
        if wanted_tool and tool_msg is None and wanted_tool in tools:
            args = {"value": "proof-mcp"} if wanted_tool == "smoke_echo" else {"memories": ["only a synthetic memory", "only a synthetic memory"]}
            delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": "call_" + user, "type": "function", "function": {"name": wanted_tool, "arguments": json.dumps(args)}}]}
            finish = "tool_calls"
        else:
            if user == "follow up":
                assert any(m.get("content") == "hello from smoke" for m in messages), messages
            if user == "tool":
                assert tool_msg and "proof-mcp" in tool_msg["content"], messages
            if user == "deny":
                assert tool_msg and "denied" in tool_msg["content"].lower() and "proof-mcp" not in tool_msg["content"], messages
            if user == "remember":
                assert tool_msg and "synthetic memory" in tool_msg["content"], messages
            if user == "remember again":
                assert tool_msg and tool_msg["content"] == "Already saved. Answer the user now.", messages
                assert any("only a synthetic memory" in str(m.get("content")) for m in messages if m["role"] == "system"), messages
            delta = {"role": "assistant", "content": f"smoke-ok: {user}"}
            finish = "stop"
        payload = [dict(delta=delta, finish_reason=None), dict(delta={}, finish_reason=finish)]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for item in payload:
            event = {"id": "smoke", "object": "chat.completion.chunk", "model": "gpt-4o-mini", "created": 1, "choices": [dict(index=0, **item)]}
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

def main():
    executable = shutil.which("llm", path=sysconfig.get_path("scripts"))
    assert executable, "Run this script with the Python that has the wheel installed."
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--published-baseline", action="store_true")
    parser.add_argument("--previous-cli", type=Path)
    args = parser.parse_args()
    minimal = args.published_baseline
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Model) as model:
        root = Path(tmp)
        worker = Thread(target=model.serve_forever, daemon=True)
        worker.start()
        env = {**os.environ, "HOME": tmp, "USERPROFILE": tmp, "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false", "PYTHONUTF8": "1"}
        for key in ("OPENAI_API_KEY", "LLM_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY", "PYTHONPATH"):
            env.pop(key, None)
        for key in list(env):
            if key.lower() in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}:
                env.pop(key)
        env["NO_PROXY"] = "127.0.0.1,localhost"

        def run(*flags, expected=None, exe=executable, stdin=b"", exit_code=0, error=""):
            proc = subprocess.run([str(exe), *flags], input=stdin, capture_output=True, cwd=root, env=env, timeout=35)
            proc.stdout = proc.stdout.decode("utf-8", errors="replace")
            proc.stderr = proc.stderr.decode("utf-8", errors="replace")
            if (proc.returncode != exit_code or (expected and expected not in proc.stdout) or error not in proc.stderr
                or (exit_code == 0 and "Error:" in proc.stdout) or "cancel scope" in proc.stderr):
                raise AssertionError(f"llm {flags}: exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
            print("PASS:", " ".join(flags))

        try:
            run("--help", expected="MCP tools")
            if not minimal:
                from importlib.metadata import version
                run("--version", expected=version("mcp-client-cli"))
                run("--list-prompts", expected="Prompt Templates")
                run("--show-memories", expected="No saved memories.")
            clidir = root / ".llm"
            if not minimal:
                # The application creates the config directory only when needed.
                clidir.mkdir(exist_ok=True)
            config = {"systemPrompt": "Today: {today_datetime}\n{memories}", "llm": {"provider": "openai", "model": "gpt-4o-mini", "api_key": "synthetic-test-key", "base_url": f"http://127.0.0.1:{model.server_port}/v1"}, "mcpServers": {}}
            path = root / "mcp-server-config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            run("--text-only", "--no-tools", "hello from smoke", expected="smoke-ok: hello from smoke",
                exe=args.previous_cli or executable)
            run("--text-only", "--no-tools", "c", "follow up", expected="smoke-ok: follow up")
            if not minimal:
                raw = "long line " * 20 + "80:key:443\tend"
                run("--text-only", "--no-tools", raw, expected=raw)
                run("--text-only", "--no-tools", "--no-intermediates", raw, expected=raw)
                png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==")
                run("--text-only", "--no-tools", "--no-intermediates", expected="smoke-ok: image", stdin=png)
                run("--text-only", "--no-tools", "simulate provider failure", exit_code=1)
                env["MCP_SMOKE_PRIVATE_PARENT_ONLY"] = "synthetic-not-a-secret"
            marker = root / "mcp-calls.txt"
            config["mcpServers"]["test"] = {"command": sys.executable, "args": [str(project / "mcp_echo.py")],
                                             "env": {"MCP_SMOKE_CALLS": str(marker)}}
            path.write_text(json.dumps(config), encoding="utf-8")
            run("--list-tools", expected="smoke_echo")
            run("--text-only", "tool", expected="smoke-ok: tool")
            if not minimal:
                run("--text-only", "remember", expected="smoke-ok: remember")
                run("--show-memories", expected="only a synthetic memory")
                run("--text-only", "remember again", expected="smoke-ok: remember again")
                with closing(sqlite3.connect(clidir / "conversations.db")) as db:
                    assert db.execute("select count(*) from items where namespace = 'memories/myself'").fetchone()[0] == 1
                run("--list-prompts", expected="smoke_greet")
                run("--text-only", "p", "smoke_greet", "Budi", expected="smoke-ok: greet Budi in a calm tone")
                run("--text-only", "p", "smoke_greet", "tone=warm", "Budi", expected="smoke-ok: greet Budi in a warm tone")
                run("p", "smoke_greet", exit_code=1, error="Missing arguments for prompt 'smoke_greet': name")
                run("p", "smoke_greet", "a", "b", "c", exit_code=1, error="Too many arguments")
                run("p", "unknown", exit_code=1, error="Prompt 'unknown' not found")
                config["mcpServers"]["copy"] = config["mcpServers"]["test"]
                path.write_text(json.dumps(config), encoding="utf-8")
                run("p", "smoke_greet", "Budi", exit_code=1, error="ambiguous")
                del config["mcpServers"]["copy"]
                config["mcpServers"]["test"]["requires_confirmation"] = ["smoke_echo"]
                path.write_text(json.dumps(config), encoding="utf-8")
                assert marker.read_text().splitlines() == ["called"]
                run("--text-only", "deny", expected="smoke-ok: deny")
                assert marker.read_text().splitlines() == ["called"]
                run("--text-only", "--no-confirmations", "tool", expected="smoke-ok: tool")
                assert marker.read_text().splitlines() == ["called", "called"]
        finally:
            model.shutdown()
            worker.join()

if __name__ == "__main__":
    main()
