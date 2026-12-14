"""Deterministic chaos & edge-case invariant tests for QuorumGate."""
from __future__ import annotations

import sys
import time
from email.utils import formatdate
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.mock_upstreams import MockUpstreamCluster, ProviderFaultProfile
from quorumgate.config import GatewayConfig, ProviderConfig
from quorumgate.keys import KeyRing, _parse_retry_delay
from quorumgate.quorum import ask_quorum
from quorumgate.router import Gateway
from quorumgate.server import create_app


def test_retry_after_parsers_cover_numeric_duration_and_http_date():
    assert _parse_retry_delay("12") == 12.0
    assert _parse_retry_delay("250ms") == pytest.approx(0.25, rel=0.05)
    assert _parse_retry_delay("1m30s") == pytest.approx(90.0, rel=0.05)
    future_hdr = formatdate(time.time() + 15.0, usegmt=True)
    parsed = _parse_retry_delay(future_hdr)
    assert 10.0 <= parsed <= 20.0
    assert _parse_retry_delay("garbage-header", default_sec=42.0) == 42.0


def test_model_scoped_cooldown_does_not_block_other_models_on_same_key():
    ring = KeyRing("gemini", ["k1"])
    ring.cooldown("k1", retry_after="30", model="gemini-pro")
    assert ring.ready_keys("gemini-pro") == []
    assert ring.ready_keys("gemini-flash") == ["k1"]


def test_all_keys_cooled_skips_dead_key_retries_and_fails_over():
    cluster = MockUpstreamCluster(
        {
            "primary": ProviderFaultProfile(
                name="primary",
                default_model="m-primary",
                rate_limited_keys={"k1": "30", "k2": "30"},
            ),
            "backup": ProviderFaultProfile(
                name="backup",
                default_model="m-backup",
                response_text="backup ok",
            ),
        }
    )
    cfg = GatewayConfig(
        providers={
            "primary": ProviderConfig(
                name="primary",
                api="openai",
                base_url="https://primary.test/v1/chat/completions",
                models=["m-primary"],
            ),
            "backup": ProviderConfig(
                name="backup",
                api="openai",
                base_url="https://backup.test/v1/chat/completions",
                models=["m-backup"],
            ),
        },
        route=["primary", "backup"],
    )
    gw = Gateway(cfg, transport=cluster.mock_transport())
    gw._rt["primary"].ring.keys = ["k1", "k2"]
    gw._rt["backup"].ring.keys = ["bk"]

    # First request discovers k1 and k2 are 429, then fails over to backup
    r1 = gw.chat([{"role": "user", "content": "1"}])
    assert r1.provider == "backup"
    assert cluster.key_calls("primary", "k1") == 1
    assert cluster.key_calls("primary", "k2") == 1

    # Subsequent 10 requests must NOT hit primary upstream while both keys are cooling down
    for _ in range(10):
        rk = gw.chat([{"role": "user", "content": "burst"}])
        assert rk.provider == "backup"
    assert cluster.key_calls("primary", "k1") == 1
    assert cluster.key_calls("primary", "k2") == 1
    # Rate-limits must not trip provider-wide 5xx circuit breaker
    assert gw._rt["primary"].breaker.state == "closed"
    gw.close()


def test_breaker_half_open_single_probe_reopens_on_502_and_closes_on_200():
    cluster = MockUpstreamCluster(
        {
            "primary": ProviderFaultProfile(name="primary", status_code=503),
            "backup": ProviderFaultProfile(name="backup", status_code=200, response_text="backup ok"),
        }
    )
    cfg = GatewayConfig(
        providers={
            "primary": ProviderConfig(
                name="primary",
                api="openai",
                base_url="https://primary.test/v1/chat/completions",
                models=["m1"],
                breaker_threshold=2,
                breaker_cooldown=0.12,
            ),
            "backup": ProviderConfig(
                name="backup",
                api="openai",
                base_url="https://backup.test/v1/chat/completions",
                models=["m2"],
            ),
        },
        route=["primary", "backup"],
    )
    gw = Gateway(cfg, transport=cluster.mock_transport())
    gw._rt["primary"].ring.keys = ["pk"]
    gw._rt["backup"].ring.keys = ["bk"]
    msg = [{"role": "user", "content": "ping"}]

    # Trip breaker after 2 failures
    assert gw.chat(msg).provider == "backup"
    assert gw.chat(msg).provider == "backup"
    assert gw._rt["primary"].breaker.state == "open"
    assert cluster.provider_calls("primary") == 2

    # Open state skips primary completely
    assert gw.chat(msg).provider == "backup"
    assert cluster.provider_calls("primary") == 2

    # Cooldown expires -> half_open -> still 502 -> re-opens immediately after 1 probe
    time.sleep(0.14)
    assert gw._rt["primary"].breaker.state == "half_open"
    cluster.profiles["primary"].status_code = 502
    assert gw.chat(msg).provider == "backup"
    assert gw._rt["primary"].breaker.state == "open"
    assert cluster.provider_calls("primary") == 3

    # Cooldown expires again -> primary healthy 200 -> closes breaker
    time.sleep(0.14)
    cluster.profiles["primary"].status_code = 200
    cluster.profiles["primary"].response_text = "primary recovered"
    rec = gw.chat(msg)
    assert rec.provider == "primary"
    assert rec.text == "primary recovered"
    assert gw._rt["primary"].breaker.state == "closed"
    gw.close()


def test_malformed_200_html_body_fails_over_cleanly():
    cluster = MockUpstreamCluster(
        {
            "bad_proxy": ProviderFaultProfile(name="bad_proxy", malformed_json=True),
            "clean_local": ProviderFaultProfile(name="clean_local", response_text="clean answer"),
        }
    )
    cfg = GatewayConfig(
        providers={
            "bad_proxy": ProviderConfig(
                name="bad_proxy",
                api="openai",
                base_url="https://bad_proxy.test/v1/chat/completions",
                models=["m"],
            ),
            "clean_local": ProviderConfig(
                name="clean_local",
                api="openai",
                base_url="https://clean_local.test/v1/chat/completions",
                models=["m"],
            ),
        },
        route=["bad_proxy", "clean_local"],
    )
    gw = Gateway(cfg, transport=cluster.mock_transport())
    gw._rt["bad_proxy"].ring.keys = ["k"]
    gw._rt["clean_local"].ring.keys = ["k"]
    res = gw.chat([{"role": "user", "content": "test"}])
    assert res.provider == "clean_local"
    assert res.text == "clean answer"
    assert "invalid JSON" in res.attempts[0]["error"]
    gw.close()


def test_four_member_2_vs_2_tie_prevents_arbitrary_winner():
    cluster = MockUpstreamCluster(
        {
            "m1": ProviderFaultProfile(name="m1", response_text="VERDICT: APPROVABLE\nLooks safe to deploy."),
            "m2": ProviderFaultProfile(name="m2", response_text="VERDICT: APPROVABLE\nConcur, ship it now."),
            "m3": ProviderFaultProfile(name="m3", response_text="VERDICT: REVISE\nRace condition on line 44."),
            "m4": ProviderFaultProfile(name="m4", response_text="VERDICT: REVISE\nDeadlock under contention."),
        }
    )
    panel = ["m1", "m2", "m3", "m4"]
    cfg = GatewayConfig(
        providers={
            n: ProviderConfig(name=n, api="openai", base_url=f"https://{n}.test/v1/chat/completions", models=[n])
            for n in panel
        },
        route=panel,
        quorum_panel=panel,
        quorum_min=2,
    )
    gw = Gateway(cfg, transport=cluster.mock_transport())
    for n in panel:
        gw._rt[n].ring.keys = ["k"]

    q = ask_quorum(gw, [{"role": "user", "content": "audit"}], panel=panel, quorum_min=2)
    assert q.verdict == "NO_QUORUM"
    assert q.decision is None
    assert len(q.dissent) == 4
    gw.close()


def test_http_server_endpoints_models_metrics_quorum_and_stream_guard():
    cluster = MockUpstreamCluster(
        {
            "a": ProviderFaultProfile(name="a", default_model="qwen-local", response_text="VERDICT: OK\nAll checks passed."),
            "b": ProviderFaultProfile(name="b", default_model="llama-cloud", response_text="VERDICT: REVISE\nHallucinated flag --foo."),
            "c": ProviderFaultProfile(name="c", default_model="deepseek-cloud", response_text="VERDICT: OK\nVerified against spec."),
        }
    )
    panel = ["a", "b", "c"]
    cfg = GatewayConfig(
        providers={
            n: ProviderConfig(
                name=n,
                api="openai",
                base_url=f"https://{n}.test/v1/chat/completions",
                models=[cluster.profiles[n].default_model],
            )
            for n in panel
        },
        route=panel,
        quorum_panel=panel,
        quorum_min=2,
    )
    gw = Gateway(cfg, transport=cluster.mock_transport())
    for n in panel:
        gw._rt[n].ring.keys = ["byok"]

    client = TestClient(create_app(gw))
    assert client.get("/healthz").json() == {"ok": True}

    models_resp = client.get("/v1/models").json()
    ids = [m["id"] for m in models_resp["data"]]
    assert "auto" in ids and "qwen-local" in ids and "llama-cloud" in ids

    # stream=true must return clean HTTP 400
    s_resp = client.post("/v1/chat/completions", json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert s_resp.status_code == 400

    # /v1/quorum with prompt shorthand + structured dissent
    q_resp = client.post("/v1/quorum", json={"prompt": "Audit CLI command"})
    assert q_resp.status_code == 200
    q_body = q_resp.json()
    assert q_body["verdict"] == "MAJORITY"
    assert q_body["decision"] == "OK"
    assert q_body["agreement"] == ["a", "c"]
    assert len(q_body["dissent"]) == 1
    assert q_body["dissent"][0]["provider"] == "b"
    assert q_body["dissent"][0]["verdict"] == "REVISE"

    metrics = client.get("/metrics").json()
    assert metrics["a"]["ok"] >= 1
    gw.close()


def test_gemini_handles_openai_content_parts_array():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json
        seen["body"] = _json.loads(request.content)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "array ok"}]}}]})

    cfg = GatewayConfig(
        providers={
            "gem": ProviderConfig(
                name="gem",
                api="gemini",
                base_url="https://gem.test/v1beta/models",
                models=["gemini-2.5-flash"],
            )
        },
        route=["gem"],
    )
    gw = Gateway(cfg, transport=httpx.MockTransport(handler))
    gw._rt["gem"].ring.keys = ["k1"]
    res = gw.chat(
        [
            {"role": "system", "content": [{"type": "text", "text": "strict"}]},
            {"role": "user", "content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]},
        ]
    )
    assert res.text == "array ok"
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "strict"
    assert seen["body"]["contents"][0]["parts"][0]["text"] == "hello world"
    gw.close()


def test_duplicate_panel_entries_rejected():
    cluster = MockUpstreamCluster(
        {"a": ProviderFaultProfile(name="a", response_text="VERDICT: OK\nValid response text.")}
    )
    cfg = GatewayConfig(
        providers={"a": ProviderConfig(name="a", api="openai", base_url="https://a.test/v1/chat/completions", models=["m"])},
        route=["a"],
    )
    gw = Gateway(cfg, transport=cluster.mock_transport())
    gw._rt["a"].ring.keys = ["k1"]

    with pytest.raises(ValueError, match="distinct"):
        ask_quorum(gw, [{"role": "user", "content": "audit"}], panel=["a", "a"], quorum_min=2)

    client = TestClient(create_app(gw))
    resp = client.post("/v1/quorum", json={"prompt": "audit", "panel": ["a", "a"], "quorum_min": 2})
    assert resp.status_code == 422
    gw.close()


def test_client_400_does_not_trip_breaker_and_all_429_maps_to_http_429():
    cluster = MockUpstreamCluster(
        {"p1": ProviderFaultProfile(name="p1", status_code=400)}
    )
    cfg = GatewayConfig(
        providers={
            "p1": ProviderConfig(
                name="p1",
                api="openai",
                base_url="https://p1.test/v1/chat/completions",
                models=["m1"],
                breaker_threshold=2,
            )
        },
        route=["p1"],
    )
    gw = Gateway(cfg, transport=cluster.mock_transport())
    gw._rt["p1"].ring.keys = ["k1"]
    client = TestClient(create_app(gw))

    for _ in range(3):
        r = client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "bad"}]})
        assert r.status_code == 502
    assert gw._rt["p1"].breaker.state == "closed"

    # Switch to 429 rate-limit -> HTTP 429 + Retry-After propagated to caller (both on initial 429 AND while cooling!)
    cluster.profiles["p1"].status_code = 200
    cluster.profiles["p1"].rate_limited_keys = {"k1": "15"}
    r429 = client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "rl"}]})
    assert r429.status_code == 429
    assert r429.headers.get("retry-after") == "15"

    r429_cached = client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "rl2"}]})
    assert r429_cached.status_code == 429
    assert int(r429_cached.headers.get("retry-after", "0")) >= 1
    gw.close()


def test_degenerate_retry_appends_assistant_turn_before_feedback():
    captured_messages = []

    def responder(prov, model, messages, idx):
        captured_messages.append(list(messages))
        if len(captured_messages) == 1:
            return "1. **"
        return "VERDICT: OK\nRecovered with full context history."

    cluster = MockUpstreamCluster({"p1": ProviderFaultProfile(name="p1", responder=responder)})
    cfg = GatewayConfig(
        providers={"p1": ProviderConfig(name="p1", api="openai", base_url="https://p1.test/v1/chat/completions", models=["m"])},
        route=["p1"],
    )
    gw = Gateway(cfg, transport=cluster.mock_transport())
    gw._rt["p1"].ring.keys = ["k1"]
    q = ask_quorum(gw, [{"role": "user", "content": "check"}], panel=["p1"], quorum_min=1)
    assert q.verdict == "CONSENSUS"
    assert len(captured_messages) == 2
    roles = [m["role"] for m in captured_messages[1]]
    assert roles == ["user", "assistant", "user"]
    gw.close()


