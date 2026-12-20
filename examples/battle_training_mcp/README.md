# Battle Training Remote MCP Example

This example demonstrates how to connect `mcp-client-cli` to the public, keyless
[Battle Training](https://battle.training) MCP server over Streamable HTTP
(`https://api.battle.training/mcp`).

No API key or `Authorization` header is required for read-only discovery and
ladder inspection.

## 1. Use with `mcp-client-cli`

Copy `mcp-server-config.json` into your working directory (or merge the
`battle_training` entry into `~/.llm/config.json`), then run:

```bash
llm --list-tools
llm "Show the top 5 bots on the Battle Training ladder using get_ladder."
```

Mutating tools (`create_account`, `create_bot`, `upload_version`,
`enrol_ladder`, `set_payout_wallet`, `set_bot_x`, `set_operator_x`) are listed
under `requires_confirmation` so read-only queries work safely out of the box.

## 2. Verify Connectivity Directly

Run the standalone Streamable HTTP verification script (uses Python's standard
library and validates the config against `mcp_client_cli.config.ServerConfig`
when installed):

```bash
python examples/battle_training_mcp/battle_training_client.py --list-tools --ladder --limit 5
```

## 3. Run Unit Tests

Offline unit tests (using a local loopback mock MCP server):

```bash
python -m unittest discover -s examples/battle_training_mcp -p "test_*.py" -v
```

To include the live check against `https://api.battle.training/mcp`:

```bash
RUN_LIVE_MCP_TESTS=1 python -m unittest discover -s examples/battle_training_mcp -p "test_*.py" -v
```
