"""Configuration management for the MCP client CLI."""

from dataclasses import dataclass, field
import os
import commentjson
from typing import Dict, List, Literal, Optional
from urllib.parse import urlsplit

from .const import CONFIG_FILE, CONFIG_DIR

@dataclass
class LLMConfig:
    """Configuration for the LLM model."""
    model: str = "gpt-4o"
    provider: str = "openai"
    api_key: Optional[str] = None
    temperature: float = 0
    base_url: Optional[str] = None

    @classmethod
    def from_dict(cls, config: dict) -> "LLMConfig":
        """Create LLMConfig from dictionary."""
        return cls(
            model=config.get("model", cls.model),
            provider=config.get("provider", cls.provider),
            api_key=config.get("api_key", os.getenv("LLM_API_KEY")),
            temperature=config.get("temperature", cls.temperature),
            base_url=config.get("base_url"),
        )

@dataclass
class ServerConfig:
    """Configuration for a local or remote MCP server."""

    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict, repr=False)
    enabled: bool = True
    exclude_tools: list[str] = field(default_factory=list)
    requires_confirmation: list[str] = field(default_factory=list)
    transport: Literal["stdio", "streamable-http", "sse"] = "stdio"
    url: str | None = field(default=None, repr=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, config: dict, *, name: str = "MCP server") -> "ServerConfig":
        """Parse and validate the transport without including secrets in errors."""
        command, url = config.get("command"), config.get("url")
        transport = config.get("transport", "streamable-http" if url is not None else "stdio")
        args, env = config.get("args") or [], config.get("env") or {}
        headers = config.get("headers") or {}
        if transport == "stdio":
            if not isinstance(command, str) or not command.strip() or url is not None:
                raise ValueError(f"{name}: stdio requires a command and no URL.")
            if headers:
                raise ValueError(f"{name}: headers are only supported for HTTP transports.")
        elif transport in ("streamable-http", "sse"):
            if command is not None or args or env:
                raise ValueError(f"{name}: {transport} uses a URL, not command, args or env.")
            if not isinstance(url, str) or not url or any(c.isspace() for c in url):
                raise ValueError(f"{name}: {transport} requires an absolute HTTP(S) URL.")
            try:
                parsed = urlsplit(url)
                valid = (
                    parsed.scheme in ("http", "https")
                    and bool(parsed.hostname)
                    and parsed.username is None
                    and parsed.password is None
                    and not parsed.fragment
                )
                _ = parsed.port  # Validate malformed ports without printing the URL.
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"{name}: expected an HTTP(S) URL without userinfo or a fragment.")
            if not isinstance(headers, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in headers.items()
            ):
                raise ValueError(f"{name}: headers must be a mapping of strings to strings.")
        else:
            raise ValueError(f"{name}: transport must be stdio, streamable-http or sse.")

        return cls(
            command=command, args=args, env=env, transport=transport, url=url, headers=headers,
            enabled=config.get("enabled", True),
            exclude_tools=config.get("exclude_tools") or [],
            requires_confirmation=config.get("requires_confirmation") or [],
        )


@dataclass
class AppConfig:
    """Main application configuration."""
    llm: LLMConfig
    system_prompt: str
    mcp_servers: Dict[str, ServerConfig]
    tools_requires_confirmation: List[str]

    @classmethod
    def load(cls) -> "AppConfig":
        """Load configuration from file."""
        config_paths = [CONFIG_FILE, CONFIG_DIR / "config.json"]
        chosen_path = next((path for path in config_paths if os.path.exists(path)), None)
        
        if chosen_path is None:
            raise FileNotFoundError(f"Could not find config file in any of: {', '.join(map(str, config_paths))}")

        with open(chosen_path, encoding='utf-8') as f:
            config = commentjson.load(f)

        # Extract tools requiring confirmation
        tools_requires_confirmation = []
        for server_config in config.get("mcpServers", {}).values():
            tools_requires_confirmation.extend(server_config.get("requires_confirmation", []))

        return cls(
            llm=LLMConfig.from_dict(config.get("llm", {})),
            system_prompt=config.get("systemPrompt", "You are a helpful assistant."),
            mcp_servers={
                name: ServerConfig.from_dict(server_config, name=f"MCP server {name!r}")
                for name, server_config in config.get("mcpServers", {}).items()
            },
            tools_requires_confirmation=tools_requires_confirmation
        )

    def get_enabled_servers(self) -> Dict[str, ServerConfig]:
        """Get only enabled server configurations."""
        return {
            name: config 
            for name, config in self.mcp_servers.items() 
            if config.enabled
        } 