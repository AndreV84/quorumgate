"""Deterministic in-process & loopback-HTTP mock LLM upstreams for chaos testing.

Simulates multi-provider OpenAI-compatible (vLLM / llama.cpp / NIM / Mistral) and
Gemini endpoints with programmable faults:
  - Per-key HTTP 429 rate-limiting with Retry-After / x-ratelimit-reset-requests headers
  - Hard upstream outages (HTTP 500 / 502 / 503, malformed JSON, empty choices)
  - Latency injection and timeout stalls
  - Scripted quorum responses (consensus, single-model hallucination dissent, 3-way split,
    and first-attempt degenerate truncation for retry verification)

Zero external network calls are ever made.
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response


@dataclass
class ProviderFaultProfile:
    """Mutable fault-injection profile for a single simulated upstream provider."""

    name: str
    default_model: str = "mock-model-v1"
    status_code: int = 200
    latency_ms: float = 0.0
    stall_ms: float = 0.0
    # key -> Retry-After header string (or None to omit header while still returning 429)
    rate_limited_keys: dict[str, str | None] = field(default_factory=dict)
    # key -> remaining allowed 200-OK calls before returning 429
    key_quotas: dict[str, int] = field(default_factory=dict)
    quota_retry_after: str = "30"
    malformed_json: bool = False
    response_text: str = "VERDICT: OK\nDeterministic mock response from upstream."
    # Optional hook: (provider_name, model, messages, attempt_index_for_provider) -> str
    responder: Callable[[str, str, list[dict], int], str] | None = None


class MockUpstreamCluster:
    """Thread-safe simulated multi-provider LLM cluster with exact call accounting."""

    def __init__(self, profiles: dict[str, ProviderFaultProfile] | None = None):
        self.profiles: dict[str, ProviderFaultProfile] = profiles or {}
        self._lock = threading.Lock()
        self._provider_calls: dict[str, int] = {}
        self._key_calls: dict[tuple[str, str], int] = {}
        self._model_key_calls: dict[tuple[str, str, str], int] = {}
        self._status_counts: dict[tuple[str, int], int] = {}
        self._events: list[dict] = []

    def add_provider(self, profile: ProviderFaultProfile) -> None:
        with self._lock:
            self.profiles[profile.name] = profile

    def reset_stats(self) -> None:
        with self._lock:
            self._provider_calls.clear()
            self._key_calls.clear()
            self._model_key_calls.clear()
            self._status_counts.clear()
            self._events.clear()

    def provider_calls(self, provider: str) -> int:
        with self._lock:
            return self._provider_calls.get(provider, 0)

    def key_calls(self, provider: str, key: str) -> int:
        with self._lock:
            return self._key_calls.get((provider, key), 0)

    def model_key_calls(self, provider: str, key: str, model: str) -> int:
        with self._lock:
            return self._model_key_calls.get((provider, key, model), 0)

    def events_snapshot(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    def _decide(
        self,
        provider: str,
        api_style: str,
        key: str,
        model: str,
        messages: list[dict],
    ) -> tuple[float, int, dict[str, str], str]:
        """Return (sleep_seconds, status_code, headers, raw_body)."""
        with self._lock:
            prof = self.profiles.get(provider)
            if prof is None:
                return 0.0, 404, {"content-type": "text/plain"}, f"unknown mock provider {provider}"

            call_idx = self._provider_calls.get(provider, 0) + 1
            self._provider_calls[provider] = call_idx
            self._key_calls[(provider, key)] = self._key_calls.get((provider, key), 0) + 1
            self._model_key_calls[(provider, key, model)] = (
                self._model_key_calls.get((provider, key, model), 0) + 1
            )

            delay_s = max(0.0, (prof.latency_ms + prof.stall_ms) / 1000.0)

            # 1. Explicit per-key 429 fault
            if key in prof.rate_limited_keys:
                ra = prof.rate_limited_keys[key]
                hdrs = {"content-type": "application/json"}
                if ra is not None:
                    hdrs["Retry-After"] = ra
                self._record_event_locked(provider, key, model, 429)
                return delay_s, 429, hdrs, json.dumps({"error": {"message": f"key {key} rate limited"}})

            # 2. Per-key quota exhaustion fault
            if key in prof.key_quotas:
                remaining = prof.key_quotas[key]
                if remaining <= 0:
                    hdrs = {"content-type": "application/json", "Retry-After": prof.quota_retry_after}
                    self._record_event_locked(provider, key, model, 429)
                    return delay_s, 429, hdrs, json.dumps({"error": {"message": f"key {key} quota exhausted"}})
                prof.key_quotas[key] = remaining - 1

            # 3. Provider-level HTTP error (e.g., 500 / 502 / 503)
            if prof.status_code >= 400:
                self._record_event_locked(provider, key, model, prof.status_code)
                return (
                    delay_s,
                    prof.status_code,
                    {"content-type": "application/json"},
                    json.dumps({"error": {"message": f"upstream {provider} HTTP {prof.status_code}"}}),
                )

            # 4. Malformed 200 JSON fault
            if prof.malformed_json:
                self._record_event_locked(provider, key, model, 200)
                return delay_s, 200, {"content-type": "text/html"}, "<html>502 Bad Gateway Proxy</html>"

            # 5. Healthy response generation
            text = (
                prof.responder(provider, model, messages, call_idx)
                if prof.responder is not None
                else prof.response_text
            )
            used_model = model or prof.default_model
            self._record_event_locked(provider, key, used_model, 200)

        if api_style == "gemini":
            body = json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]})
        else:
            body = json.dumps(
                {
                    "id": f"mock-{provider}-{call_idx}",
                    "object": "chat.completion",
                    "model": used_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )
        return delay_s, 200, {"content-type": "application/json"}, body

    def _record_event_locked(self, provider: str, key: str, model: str, status: int) -> None:
        self._status_counts[(provider, status)] = self._status_counts.get((provider, status), 0) + 1
        if len(self._events) < 2000:
            self._events.append(
                {
                    "t": time.monotonic(),
                    "provider": provider,
                    "key": key,
                    "model": model,
                    "status": status,
                }
            )

    def create_asgi_app(self) -> FastAPI:
        """Create a FastAPI ASGI application serving all configured mock providers."""
        app = FastAPI(title="MockUpstreamCluster")

        @app.get("/healthz")
        async def healthz():
            return {"ok": True}

        @app.post("/providers/{provider}/v1/chat/completions")
        async def openai_chat(provider: str, request: Request):
            auth = request.headers.get("authorization", "")
            key = auth[7:].strip() if auth.lower().startswith("bearer ") else auth.strip()
            raw = await request.body()
            payload = json.loads(raw) if raw else {}
            model = str(payload.get("model") or "")
            messages = payload.get("messages") or []
            delay_s, status, headers, body = self._decide(provider, "openai", key, model, messages)
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            return Response(content=body, status_code=status, headers=headers)

        @app.post("/providers/{provider}/v1beta/models/{model_action:path}")
        async def gemini_generate(provider: str, model_action: str, request: Request):
            key = request.headers.get("x-goog-api-key", "").strip()
            model = model_action.split(":", 1)[0]
            raw = await request.body()
            payload = json.loads(raw) if raw else {}
            contents = payload.get("contents") or []
            messages = [
                {
                    "role": c.get("role", "user"),
                    "content": "".join(p.get("text", "") for p in (c.get("parts") or [])),
                }
                for c in contents
            ]
            delay_s, status, headers, body = self._decide(provider, "gemini", key, model, messages)
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            return Response(content=body, status_code=status, headers=headers)

        return app

    def mock_transport(self) -> httpx.MockTransport:
        """Return a synchronous httpx.MockTransport backed by the same fault cluster."""

        def handler(request: httpx.Request) -> httpx.Response:
            parts = [p for p in request.url.path.split("/") if p]
            # Support both /providers/<name>/... and host-based https://<name>.test/...
            if len(parts) >= 2 and parts[0] == "providers":
                provider = parts[1]
                rest = "/".join(parts[2:])
            else:
                host = request.url.host or ""
                provider = host.split(".", 1)[0]
                rest = "/".join(parts)

            raw = request.content
            payload = json.loads(raw) if raw else {}
            if ":generateContent" in rest:
                key = request.headers.get("x-goog-api-key", "").strip()
                model_seg = rest.split("/")[-1]
                model = model_seg.split(":", 1)[0]
                contents = payload.get("contents") or []
                messages = [
                    {
                        "role": c.get("role", "user"),
                        "content": "".join(p.get("text", "") for p in (c.get("parts") or [])),
                    }
                    for c in contents
                ]
                delay_s, status, headers, body = self._decide(provider, "gemini", key, model, messages)
            else:
                auth = request.headers.get("authorization", "")
                key = auth[7:].strip() if auth.lower().startswith("bearer ") else auth.strip()
                model = str(payload.get("model") or "")
                messages = payload.get("messages") or []
                delay_s, status, headers, body = self._decide(provider, "openai", key, model, messages)

            if delay_s > 0:
                time.sleep(delay_s)
            return httpx.Response(status_code=status, headers=headers, content=body.encode("utf-8"))

        return httpx.MockTransport(handler)


@contextmanager
def run_loopback_uvicorn(app: FastAPI) -> Iterator[str]:
    """Run an ASGI app on a real 127.0.0.1 ephemeral TCP socket via uvicorn (with TCP_NODELAY)."""
    probe_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe_sock.bind(("127.0.0.1", 0))
    port = probe_sock.getsockname()[1]
    probe_sock.close()
    base_url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
        lifespan="off",
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # safe inside background thread
    # Let uvicorn create its own asyncio listener so TCP_NODELAY is set on accepted sockets
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10.0
    ready = False
    nodelay = httpx.HTTPTransport(socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)])
    with httpx.Client(transport=nodelay, timeout=1.0) as probe:
        while time.monotonic() < deadline:
            try:
                r = probe.get(f"{base_url}/healthz")
                if r.status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                time.sleep(0.02)
    if not ready:
        server.should_exit = True
        raise RuntimeError(f"uvicorn loopback server on {base_url} failed to start within 10s")

    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
