"""Gateway: OpenAI-schema chat with failover cascade, key rotation, breaker."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import httpx

from .breaker import Breaker
from .config import GatewayConfig, ProviderConfig, provider_keys
from .keys import KeyRing
from .providers import ProviderError, post_gemini_generate, post_openai_chat


@dataclass
class ChatResult:
    text: str
    model: str
    provider: str
    attempts: list[dict]


@dataclass
class _ProviderRuntime:
    config: ProviderConfig
    ring: KeyRing
    breaker: Breaker
    calls_ok: int = 0
    calls_fail: int = 0
    last_error: str | None = None


class Gateway:
    def __init__(self, config: GatewayConfig, transport: httpx.BaseTransport | None = None):
        self.config = config
        self.transport = transport
        self._rt: dict[str, _ProviderRuntime] = {}
        self._lock = threading.Lock()
        for name in config.route:
            pc = config.providers[name]
            self._rt[name] = _ProviderRuntime(
                config=pc, ring=KeyRing(name, provider_keys(pc)), breaker=Breaker(name, pc.breaker_threshold, pc.breaker_cooldown)
            )

    def telemetry(self) -> dict:
        return {
            name: {
                "ok": rt.calls_ok,
                "fail": rt.calls_fail,
                "last_error": rt.last_error,
                "breaker": rt.breaker.is_open() or "closed",
            }
            for name, rt in self._rt.items()
        }

    def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        route: list[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatResult:
        """Try providers in route order; first success wins. Raises ProviderError when all fail."""
        order = route or self.config.route
        attempts: list[dict] = []
        last_err: ProviderError | None = None
        for name in order:
            rt = self._rt.get(name)
            if rt is None:
                attempts.append({"provider": name, "error": "unknown provider"})
                continue
            reason = rt.breaker.is_open()
            if reason:
                attempts.append({"provider": name, "error": f"skipped ({reason})"})
                continue
            try:
                text, used_model = self._call_one(rt, messages, model, max_tokens, temperature)
            except ProviderError as e:
                rt.breaker.record_failure(str(e))
                rt.calls_fail += 1
                rt.last_error = str(e)[:200]
                # 429 key cooldowns are already applied per-key inside _call_one;
                # do not cooldown again here (rotation may have moved to another key).
                attempts.append({"provider": name, "error": str(e)[:200]})
                last_err = e
                continue
            rt.breaker.record_success()
            rt.calls_ok += 1
            rt.last_error = None
            return ChatResult(text=text, model=used_model, provider=name, attempts=attempts)
        raise ProviderError(f"all providers failed: {last_err or 'no providers configured'}")

    def _call_one(
        self,
        rt: _ProviderRuntime,
        messages: list[dict],
        model: str | None,
        max_tokens: int | None,
        temperature: float | None,
    ) -> tuple[str, str]:
        pc = rt.config
        wanted = model or (pc.models[0] if pc.models else None)
        if not wanted:
            raise ProviderError(f"provider {pc.name}: no model configured")
        tokens = max_tokens or pc.max_tokens
        for key in rt.ring.ordered(wanted):
            try:
                if pc.api == "gemini":
                    contents, system = _openai_to_gemini(messages)
                    payload: dict = {"contents": contents, "generationConfig": {"maxOutputTokens": tokens}}
                    if temperature is not None:
                        payload["generationConfig"]["temperature"] = temperature
                    if system:
                        payload["systemInstruction"] = {"parts": [{"text": system}]}
                    return post_gemini_generate(
                        pc.base_url, key, wanted, payload, timeout=pc.timeout, transport=self.transport
                    )
                payload = {"model": wanted, "messages": messages, "max_tokens": tokens}
                if temperature is not None:
                    payload["temperature"] = temperature
                return post_openai_chat(pc.base_url, key, payload, timeout=pc.timeout, transport=self.transport)
            except ProviderError as e:
                if e.status == 429 and e.retry_after:
                    rt.ring.cooldown(key, e.retry_after, model=wanted)
                    continue  # next key on this provider
                raise
        raise ProviderError(f"provider {pc.name}: all {len(rt.ring.keys) or 0} keys rate-limited")


def _openai_to_gemini(messages: list[dict]) -> tuple[list[dict], str]:
    """Convert OpenAI messages to gemini contents; system prompt extracted separately."""
    contents: list[dict] = []
    system_parts: list[str] = []
    for msg in messages:
        role, content = msg.get("role", "user"), msg.get("content", "")
        if role == "system":
            system_parts.append(content if isinstance(content, str) else "")
        else:
            contents.append({"role": "model" if role == "assistant" else "user", "parts": [{"text": content}]})
    return contents, "\n".join(p for p in system_parts if p)
