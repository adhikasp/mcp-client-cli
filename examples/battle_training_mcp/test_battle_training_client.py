"""Unit tests for the Battle Training Streamable HTTP MCP example."""

from __future__ import annotations

import json
import os
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from battle_training_client import (
    DEFAULT_CONFIG_PATH,
    BattleTrainingMCPClient,
    format_ladder_summary,
    load_battle_training_config,
    parse_streamable_http_payload,
)


class _MockMCPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        method = payload.get("method")
        req_id = payload.get("id", 1)

        if method == "initialize":
            body = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "serverInfo": {"name": "battle.training", "version": "0.1.0"},
                },
            }
            raw = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", "mock-session-1")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if method == "tools/list":
            body = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {"name": "get_ladder", "description": "Get public ladder"},
                        {"name": "get_rules", "description": "Get rules"},
                    ]
                },
            }
            sse = f"event: message\ndata: {json.dumps(body)}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)
            return

        if method == "tools/call" and payload.get("params", {}).get("name") == "get_ladder":
            ladder_data = {
                "entries": [
                    {"rank": 1, "bot": "alpha", "version": "alpha-1", "handle": "alice"},
                    {"rank": 2, "bot": "beta", "version": "beta-2", "handle": "bob"},
                ]
            }
            body = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(ladder_data)}]},
            }
            raw = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_response(404)
        self.end_headers()


class BattleTrainingExampleTests(unittest.TestCase):
    def test_load_default_config(self) -> None:
        settings = load_battle_training_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(settings.name, "battle_training")
        self.assertEqual(settings.transport, "streamable-http")
        self.assertEqual(settings.url, "https://api.battle.training/mcp")
        self.assertTrue(settings.enabled)
        self.assertIn("create_bot", settings.requires_confirmation)

    def test_parse_sse_and_json_payloads(self) -> None:
        sse = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n'
        self.assertEqual(
            parse_streamable_http_payload("text/event-stream", sse)["result"]["ok"],
            True,
        )
        self.assertEqual(
            parse_streamable_http_payload("application/json", '{"result":{"ok":true}}')["result"]["ok"],
            True,
        )

    def test_format_ladder_summary(self) -> None:
        summary = format_ladder_summary(
            {"entries": [{"rank": 1, "bot": "alpha", "version": "alpha-1", "handle": "alice"}]},
            limit=1,
        )
        self.assertIn("1 | alpha | alpha-1 | alice", summary)

    def test_client_against_mock_streamable_http_server(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockMCPHandler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/mcp"
            client = BattleTrainingMCPClient(url, timeout=5.0)
            init_res = client.initialize()
            self.assertEqual(init_res["serverInfo"]["name"], "battle.training")
            self.assertEqual(client.session_id, "mock-session-1")

            tools = client.list_tools()
            self.assertEqual([t["name"] for t in tools], ["get_ladder", "get_rules"])

            ladder = client.get_ladder()
            self.assertEqual(len(ladder["entries"]), 2)
            self.assertEqual(ladder["entries"][0]["bot"], "alpha")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    @unittest.skipUnless(
        os.environ.get("RUN_LIVE_MCP_TESTS") == "1",
        "Set RUN_LIVE_MCP_TESTS=1 to run live network tests",
    )
    def test_live_battle_training_endpoint(self) -> None:
        settings = load_battle_training_config(Path(DEFAULT_CONFIG_PATH))
        client = BattleTrainingMCPClient(settings.url)
        client.initialize()
        tools = client.list_tools()
        self.assertGreaterEqual(len(tools), 20)
        self.assertIn("get_ladder", [t["name"] for t in tools])
        ladder = client.get_ladder()
        self.assertIsInstance(ladder.get("entries"), list)


if __name__ == "__main__":
    unittest.main()
