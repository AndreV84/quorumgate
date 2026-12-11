import httpx

from quorumgate.config import GatewayConfig, ProviderConfig
from quorumgate.quorum import ask_quorum, extract_verdict
from quorumgate.router import Gateway


def _openai_body(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "model": "m"}


def test_extract_verdict_variants():
    assert extract_verdict("VERDICT: OK\nrest") == "OK"
    assert extract_verdict("**VERDICT** - REVISE\nx") == "REVISE"
    assert extract_verdict("- APPROVED") == "APPROVABLE"
    assert extract_verdict("random text") == "UNKNOWN"
    assert extract_verdict("") == "UNKNOWN"


def _two_provider_gateway(handler):
    cfg = GatewayConfig(
        providers={
            "p1": ProviderConfig(name="p1", api="openai", base_url="https://p1.test/v1", models=["m"], keys_env=[]),
            "p2": ProviderConfig(name="p2", api="openai", base_url="https://p2.test/v1", models=["m"], keys_env=[]),
        },
        route=["p1", "p2"],
    )
    gw = Gateway(cfg, transport=httpx.MockTransport(handler))
    for name in ("p1", "p2"):
        gw._rt[name].ring.keys = ["test-key"]
    return gw


def test_consensus_when_all_agree():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_openai_body("VERDICT: OK\nlooks fine, ship it"))

    gw = _two_provider_gateway(handler)
    res = ask_quorum(gw, [{"role": "user", "content": "review"}], panel=["p1", "p2"], quorum_min=2)
    assert res.verdict == "CONSENSUS"
    assert res.tally == {"OK": 2}


def test_majority_with_error_vote_excluded():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "p1.test":
            return httpx.Response(200, json=_openai_body("VERDICT: OK\nanswer body long enough"))
        if request.url.host == "p2.test":
            return httpx.Response(500, text="down")  # error vote: excluded from tally
        return httpx.Response(200, json=_openai_body("VERDICT: OK\nalso agrees here"))

    cfg = GatewayConfig(
        providers={
            "p1": ProviderConfig(name="p1", api="openai", base_url="https://p1.test/v1", models=["m"], keys_env=[]),
            "p2": ProviderConfig(name="p2", api="openai", base_url="https://p2.test/v1", models=["m"], keys_env=[]),
            "p3": ProviderConfig(name="p3", api="openai", base_url="https://p3.test/v1", models=["m"], keys_env=[]),
        },
        route=["p1", "p2", "p3"],
    )
    gw = Gateway(cfg, transport=httpx.MockTransport(handler))
    for name in ("p1", "p2", "p3"):
        gw._rt[name].ring.keys = ["test-key"]
    res = ask_quorum(gw, [{"role": "user", "content": "review"}], panel=["p1", "p2", "p3"], quorum_min=2)
    # 2 OK votes reach quorum_min, but one member errored -> not unanimous
    assert res.verdict == "MAJORITY"
    assert res.tally == {"OK": 2}
    assert res.agreement == ["p1", "p3"]
    assert next(v for v in res.votes if v.provider == "p2").verdict == "ERROR"


def test_tie_below_quorum_is_no_quorum():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "p1.test":
            return httpx.Response(200, json=_openai_body("VERDICT: OK\nanswer body long enough"))
        return httpx.Response(200, json=_openai_body("VERDICT: REVISE\nneeds work here"))

    gw = _two_provider_gateway(handler)
    res = ask_quorum(gw, [{"role": "user", "content": "review"}], panel=["p1", "p2"], quorum_min=2)
    assert res.verdict == "NO_QUORUM"


def test_degenerate_answer_gets_one_feedback_retry():
    attempts = {"p1": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "p1.test":
            attempts["p1"] += 1
            if attempts["p1"] == 1:
                return httpx.Response(200, json=_openai_body("1. **"))  # truncated fragment
            return httpx.Response(200, json=_openai_body("VERDICT: OK\nfixed, answer is complete now"))
        return httpx.Response(200, json=_openai_body("VERDICT: OK\nfine, complete answer"))

    gw = _two_provider_gateway(handler)
    res = ask_quorum(gw, [{"role": "user", "content": "review"}], panel=["p1", "p2"], quorum_min=2)
    assert attempts["p1"] == 2
    assert res.verdict == "CONSENSUS"
    p1 = next(v for v in res.votes if v.provider == "p1")
    assert p1.retried is True
