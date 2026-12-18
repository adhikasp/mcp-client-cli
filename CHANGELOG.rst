Changelog
=========

v1.0.6 (2026-12-18)
-------------------

- Restore MCP tool discovery and invocation with MCP Python SDK 2.3.
- Switch to the supported LangChain agent factory and close MCP subprocesses
  cleanly. Existing completed SQLite conversations can still be resumed.
- Apply configured tool approvals before execution and deny them without
  interactive input. Avoid saving the same memory repeatedly.
- Add installed-wheel smoke tests for Linux, macOS, and Windows on Python
  3.12 and 3.14.
