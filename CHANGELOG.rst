Changelog
=========

v1.1.1 (2026-12-30)
-------------------

- Print ``--text-only`` output exactly as the model wrote it. Long lines are no
  longer wrapped, tabs are kept, and text such as ``80:key:443`` is no longer
  turned into an emoji. Thanks to Lingga Ardyansyah (#59).
- Send saved memories to the model in the example prompt, and tell the model
  to answer when it tries to save the same memory again (#56).

v1.1.0 (2026-12-18)
-------------------

- Connect to remote MCP servers using Streamable HTTP (the default for URL
  entries) or legacy SSE (``"transport": "sse"``). Command-based stdio servers
  continue to work unchanged.
- Set optional HTTP headers per server. Remote connection failures do not
  print credentials, and remote tools are discovered with the current
  credentials rather than reused from a local cache.
- Thanks to HyokaChen for the original remote transport contribution (#32).

v1.0.6 (2026-12-18)
-------------------

- Restore MCP tool discovery and invocation with MCP Python SDK 2.3.
- Switch to the supported LangChain agent factory and close MCP subprocesses
  cleanly. Existing completed SQLite conversations can still be resumed.
- Apply configured tool approvals before execution and deny them without
  interactive input. Avoid saving the same memory repeatedly.
- Add installed-wheel smoke tests for Linux, macOS, and Windows on Python
  3.12 and 3.14.
