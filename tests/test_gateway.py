import json

import httpx
import pytest

from quorumgate.config import GatewayConfig, ProviderConfig
from quorumgate.providers import ProviderError
from quorumgate.router import Gateway


def _openai_body(text, model="m1"):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "model": model}


def _mk_transport(handler):
    return httpx.MockTransport(handler)


def _cfg(tmp_path, providers, route=None, quorum=None):
    return GatewayConfig(providers=providers, route=route or list(providers), quorum_panel=quorum or [])


def test_failover_to_second_provider():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "flaky.test":
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json=_openai_body("hello from backup"))

    cfg = _cfg(
        None,
        {
            "flaky": ProviderConfig(name="flaky", api="openai", base_url="https://flaky.test/v1/chat/completions", models=["m"], keys_env=[]),
            "backup": ProviderConfig(name="backup", api="openai", base_url="https://backup.test/v1/chat/completions", models=["m"], keys_env=[]),
        },
    )
    gw = Gateway(cfg, transport=_mk_transport(handler))
    for name in ("flaky", "backup"):
        gw._rt[name].ring.keys = ["test-key"]
    res = gw.chat([{"role": "user", "content": "hi"}])
    assert res.provider == "backup"
    assert res.text == "hello from backup"
    assert len(calls) == 2


def test_429_rotates_key_then_fails_over():
    seen_auth = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers["Authorization"])
        if "key-b" in request.headers["Authorization"]:
            return httpx.Response(200, json=_openai_body("ok"))
        return httpx.Response(429, text="rate limited", headers={"Retry-After": "60"})

    cfg = _cfg(
        None,
        {"a": ProviderConfig(name="a", api="openai", base_url="https://a.test/v1/chat/completions", models=["m"], keys_env=[])},
    )
    gw = Gateway(cfg, transport=_mk_transport(handler))
    # Inject two keys directly (env-independent).
    gw._rt["a"].ring.keys = ["key-a", "key-b"]
    res = gw.chat([{"role": "user", "content": "hi"}])
    assert res.text == "ok"
    assert len(seen_auth) == 2  # first key 429'd, second key succeeded
    # first key must now be cooling down for model m
    ordered = gw._rt["a"].ring.ordered("m")
    assert ordered[0] == "key-b"


def test_breaker_opens_after_threshold_and_skips():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "down.test":
            return httpx.Response(500, text="down")
        return httpx.Response(200, json=_openai_body("ok"))

    cfg = _cfg(
        None,
        {
            "down": ProviderConfig(name="down", api="openai", base_url="https://down.test/v1", models=["m"], breaker_threshold=2, breaker_cooldown=60.0),
            "up": ProviderConfig(name="up", api="openai", base_url="https://up.test/v1", models=["m"]),
        },
    )
    gw = Gateway(cfg, transport=_mk_transport(handler))
    for name in ("down", "up"):
        gw._rt[name].ring.keys = ["test-key"]
    msgs = [{"role": "user", "content": "hi"}]
    # Two direct failures on "down" reach its breaker threshold of 2.
    for _ in range(2):
        with pytest.raises(ProviderError):
            gw.chat(msgs, route=["down"])
    # Breaker on "down" is now open; the default route must skip it entirely.
    res = gw.chat(msgs)
    assert res.provider == "up"
    assert gw._rt["down"].breaker.is_open()


def test_gemini_conversion_and_success():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path.endswith(":generateContent")
        assert body["contents"][0]["parts"][0]["text"] == "hi"
        assert body["systemInstruction"]["parts"][0]["text"] == "be terse"
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "pong"}]}}]})

    cfg = _cfg(
        None,
        {"g": ProviderConfig(name="g", api="gemini", base_url="https://g.test/v1beta/models", models=["gemini-x"], keys_env=[])},
    )
    gw = Gateway(cfg, transport=_mk_transport(handler))
    gw._rt["g"].ring.keys = ["test-key"]
    res = gw.chat([{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}])
    assert res.text == "pong"
    assert res.model == "gemini-x"


def test_no_key_provider_raises_clean():
    cfg = _cfg(None, {"a": ProviderConfig(name="a", api="openai", base_url="https://a.test/v1", models=["m"], keys_env=["MISSING_VAR"])})
    gw = Gateway(cfg)
    with pytest.raises(ProviderError):
        gw.chat([{"role": "user", "content": "hi"}])
