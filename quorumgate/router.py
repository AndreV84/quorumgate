"""Gateway: OpenAI-schema chat with failover cascade, key rotation, breaker."""
from __future__ import annotations

import math
import socket
import threading
import time
from dataclasses import dataclass

import httpx

from .breaker import Breaker
from .config import GatewayConfig, ProviderConfig, provider_keys
from .keys import KeyRing
from .providers import ProviderError, _extract_chat_text, post_gemini_generate, post_openai_chat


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


_AUTO_MODEL_ALIASES = frozenset({"", "auto", "default"})


class Gateway:
    def __init__(
        self,
        config: GatewayConfig,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ):
        self.config = config
        self.transport = transport
        self._owns_client = client is None
        if client is not None:
            self._client = client
        elif transport is not None:
            self._client = httpx.Client(
                transport=transport,
                limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
            )
        else:
            self._client = httpx.Client(
                transport=httpx.HTTPTransport(
                    limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
                    socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)],
                ),
            )
        self._rt: dict[str, _ProviderRuntime] = {}
        self._lock = threading.Lock()
        # Initialize all declared providers (both default route and quorum-only / explicit routes).
        ordered_names = list(dict.fromkeys([*config.route, *config.providers.keys()]))
        for name in ordered_names:
            pc = config.providers.get(name)
            if pc is None:
                continue
            self._rt[name] = _ProviderRuntime(
                config=pc,
                ring=KeyRing(name, provider_keys(pc)),
                breaker=Breaker(name, pc.breaker_threshold, pc.breaker_cooldown),
            )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def telemetry(self) -> dict:
        with self._lock:
            return {
                name: {
                    "ok": rt.calls_ok,
                    "fail": rt.calls_fail,
                    "last_error": rt.last_error,
                    "breaker": rt.breaker.is_open() or "closed",
                    "breaker_state": rt.breaker.state,
                    "breaker_reason": rt.breaker.is_open(),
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
        statuses: list[int] = []
        retry_afters: list[str] = []
        for name in order:
            rt = self._rt.get(name)
            if rt is None:
                attempts.append({"provider": name, "error": "unknown provider"})
                continue
            reason = rt.breaker.before_call()
            if reason:
                attempts.append({"provider": name, "error": f"skipped ({reason})"})
                continue
            try:
                text, used_model = self._call_one(rt, messages, model, max_tokens, temperature)
            except ProviderError as e:
                if e.status is not None:
                    statuses.append(e.status)
                if e.retry_after:
                    retry_afters.append(e.retry_after)
                if e.status == 429 or (
                    e.status is not None
                    and 400 <= e.status < 500
                    and e.status not in (401, 402, 403, 408)
                ):
                    # Release any half-open probe slot without tripping provider-wide breaker on 429s
                    # or caller-side 4xx validation errors (e.g. 400/422).
                    rt.breaker.release_probe()
                else:
                    rt.breaker.record_failure(str(e))
                with self._lock:
                    rt.calls_fail += 1
                    rt.last_error = str(e)[:200]
                attempts.append({"provider": name, "error": str(e)[:200]})
                last_err = e
                continue
            except Exception as e:
                rt.breaker.record_failure(str(e))
                with self._lock:
                    rt.calls_fail += 1
                    rt.last_error = str(e)[:200]
                raise
            rt.breaker.record_success()
            with self._lock:
                rt.calls_ok += 1
                rt.last_error = None
            return ChatResult(text=text, model=used_model, provider=name, attempts=attempts)
        final_status = 429 if (statuses and all(s == 429 for s in statuses)) else (last_err.status if last_err else None)
        final_ra = (last_err.retry_after if (last_err and last_err.retry_after) else (retry_afters[0] if retry_afters else None))
        raise ProviderError(
            f"all providers failed: {last_err or 'no providers configured'}",
            status=final_status,
            retry_after=final_ra if final_status == 429 else None,
        )

    def _call_one(
        self,
        rt: _ProviderRuntime,
        messages: list[dict],
        model: str | None,
        max_tokens: int | None,
        temperature: float | None,
    ) -> tuple[str, str]:
        pc = rt.config
        explicit_model = None if (model is None or model.strip().lower() in _AUTO_MODEL_ALIASES) else model
        wanted = explicit_model or (pc.models[0] if pc.models else None)
        if not wanted:
            raise ProviderError(f"provider {pc.name}: no model configured")
        if not rt.ring.keys:
            raise ProviderError(f"provider {pc.name}: no API keys configured")
        tokens = max_tokens or pc.max_tokens
        ready = rt.ring.ready_keys(wanted)
        if not ready:
            rem = rt.ring.min_cooling_remaining(wanted)
            ra_hdr = str(max(1, math.ceil(rem))) if rem is not None else None
            raise ProviderError(
                f"provider {pc.name}: all {len(rt.ring.keys)} keys cooling down for model {wanted}",
                status=429,
                retry_after=ra_hdr,
            )
        last_ra: str | None = None
        for key in ready:
            try:
                if pc.api == "gemini":
                    contents, system = _openai_to_gemini(messages)
                    payload: dict = {"contents": contents, "generationConfig": {"maxOutputTokens": tokens}}
                    if temperature is not None:
                        payload["generationConfig"]["temperature"] = temperature
                    if system:
                        payload["systemInstruction"] = {"parts": [{"text": system}]}
                    return post_gemini_generate(
                        pc.base_url, key, wanted, payload, timeout=pc.timeout, client=self._client
                    )
                payload = {"model": wanted, "messages": messages, "max_tokens": tokens}
                if temperature is not None:
                    payload["temperature"] = temperature
                return post_openai_chat(
                    pc.base_url, key, payload, timeout=pc.timeout, client=self._client
                )
            except ProviderError as e:
                if e.status == 429:
                    last_ra = e.retry_after or last_ra
                    rt.ring.cooldown(key, e.retry_after, model=wanted)
                    continue  # next ready key on this provider
                raise
        raise ProviderError(f"provider {pc.name}: all {len(rt.ring.keys)} keys rate-limited", status=429, retry_after=last_ra)


def _openai_to_gemini(messages: list[dict]) -> tuple[list[dict], str]:
    """Convert OpenAI messages (string or content-part array) to Gemini contents."""
    contents: list[dict] = []
    system_parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        text = _extract_chat_text(msg.get("content", ""))
        if role == "system":
            if text:
                system_parts.append(text)
        else:
            contents.append({"role": "model" if role == "assistant" else "user", "parts": [{"text": text}]})
    return contents, "\n".join(system_parts)
