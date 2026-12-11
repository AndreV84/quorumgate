"""Configuration model: providers are declared in TOML, keys come from the environment.

Example providers block:

    [providers.nim]
    api = "openai"                      # openai | gemini
    base_url = "https://integrate.api.nvidia.com/v1/chat/completions"
    keys_env = ["NIM_KEY", "NIM_KEY2"]  # env var names, never key material
    models = ["meta/llama-3.3-70b-instruct"]
    priority = 20                       # lower = tried first in the default route

    [providers.gemini]
    api = "gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta/models"
    keys_env = ["GEMINI_API_KEY", "GEMINI_API_KEY2"]
    models = ["gemini-2.0-flash"]
    priority = 30
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


@dataclass
class ProviderConfig:
    name: str
    api: str  # "openai" | "gemini"
    base_url: str
    keys_env: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    priority: int = 100
    timeout: float = 60.0
    max_tokens: int = 1024
    breaker_threshold: int = 3
    breaker_cooldown: float = 120.0


@dataclass
class GatewayConfig:
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    route: list[str] = field(default_factory=list)  # default failover order
    quorum_panel: list[str] = field(default_factory=list)
    quorum_min: int = 2


def load_config(path: str) -> GatewayConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    providers: dict[str, ProviderConfig] = {}
    for name, body in (raw.get("providers") or {}).items():
        providers[name] = ProviderConfig(
            name=name,
            api=body.get("api", "openai"),
            base_url=body["base_url"],
            keys_env=list(body.get("keys_env", [])),
            models=list(body.get("models", [])),
            priority=int(body.get("priority", 100)),
            timeout=float(body.get("timeout", 60.0)),
            max_tokens=int(body.get("max_tokens", 1024)),
            breaker_threshold=int(body.get("breaker_threshold", 3)),
            breaker_cooldown=float(body.get("breaker_cooldown", 120.0)),
        )
    cfg = GatewayConfig(
        providers=providers,
        route=list(raw.get("route", [])),
        quorum_panel=list(raw.get("quorum", {}).get("panel", [])),
        quorum_min=int(raw.get("quorum", {}).get("min", 2)),
    )
    if not cfg.route:
        cfg.route = sorted(providers, key=lambda n: providers[n].priority)
    return cfg


def provider_keys(pc: ProviderConfig) -> list[str]:
    """Resolve configured env var names to present key material; missing ones are skipped."""
    return [os.environ[n] for n in pc.keys_env if os.environ.get(n)]
