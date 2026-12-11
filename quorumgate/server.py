"""FastAPI server exposing the gateway as an OpenAI-compatible endpoint.

    POST /v1/chat/completions   -> OpenAI schema in/out, failover across the route
    POST /v1/quorum             -> {"messages": [...], "panel": ["a","b"], "quorum_min": 2}
    GET  /healthz, /metrics
"""
from __future__ import annotations

import os
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import load_config
from .quorum import ask_quorum
from .router import Gateway

app = FastAPI(title="QuorumGate", version="0.1.0")
_gateway: Gateway | None = None


def get_gateway() -> Gateway:
    global _gateway
    if _gateway is None:
        cfg_path = os.environ.get("QUORUMGATE_CONFIG", "quorumgate.toml")
        _gateway = Gateway(load_config(cfg_path))
    return _gateway


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[dict] = Field(min_length=1)
    max_tokens: int | None = None
    temperature: float | None = None
    route: list[str] | None = None  # non-standard: explicit failover order


class QuorumRequest(BaseModel):
    messages: list[dict] = Field(min_length=1)
    panel: list[str] | None = None
    quorum_min: int | None = None
    require_verdict: bool = True
    max_tokens: int | None = None
    temperature: float | None = None


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    t0 = time.monotonic()
    try:
        res = get_gateway().chat(
            req.messages, model=req.model, route=req.route,
            max_tokens=req.max_tokens, temperature=req.temperature,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)[:300])
    return {
        "id": f"qg-{int(t0 * 1000)}",
        "object": "chat.completion",
        "model": res.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": res.text}, "finish_reason": "stop"}],
        "usage": {"quorumgate": {"provider": res.provider, "elapsed_s": round(time.monotonic() - t0, 3)}},
        "quorumgate": {"provider": res.provider, "attempts": res.attempts},
    }


@app.post("/v1/quorum")
def quorum(req: QuorumRequest):
    gw = get_gateway()
    panel = req.panel or gw.config.quorum_panel
    if not panel:
        raise HTTPException(status_code=400, detail="no panel configured")
    qmin = req.quorum_min or gw.config.quorum_min
    result = ask_quorum(
        gw, req.messages, panel, quorum_min=qmin, require_verdict=req.require_verdict,
        max_tokens=req.max_tokens, temperature=req.temperature,
    )
    return {
        "verdict": result.verdict,
        "tally": result.tally,
        "agreement": result.agreement,
        "votes": [
            {"provider": v.provider, "model": v.model, "verdict": v.verdict,
             "elapsed_s": round(v.elapsed_s, 2), "error": v.error, "retried": v.retried}
            for v in result.votes
        ],
    }


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/metrics")
def metrics():
    return get_gateway().telemetry()
