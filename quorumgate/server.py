"""FastAPI server exposing the gateway as an OpenAI-compatible endpoint.

    POST /v1/chat/completions   -> OpenAI schema in/out, failover across the route
    POST /v1/quorum             -> {"messages": [...], "panel": ["a","b"], "quorum_min": 2}
    GET  /v1/models             -> OpenAI-compatible model listing
    GET  /healthz, /metrics
"""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import os
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from .config import load_config
from .providers import ProviderError
from .quorum import ask_quorum
from .router import Gateway

_gateway: Gateway | None = None
_gw_lock = threading.Lock()


def get_gateway() -> Gateway:
    global _gateway
    if _gateway is None:
        with _gw_lock:
            if _gateway is None:
                cfg_path = os.environ.get("QUORUMGATE_CONFIG", "quorumgate.toml")
                _gateway = Gateway(load_config(cfg_path))
    return _gateway


def set_gateway(gateway: Gateway | None) -> None:
    global _gateway
    with _gw_lock:
        old = _gateway
        _gateway = gateway
    if old is not None and old is not gateway:
        old.close()


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[dict] = Field(min_length=1)
    max_tokens: int | None = None
    temperature: float | None = None
    stream: bool = False
    route: list[str] | None = None  # non-standard: explicit failover order


class QuorumRequest(BaseModel):
    messages: list[dict] | None = None
    prompt: str | None = None
    panel: list[str] | None = None
    quorum_min: int | None = Field(default=None, ge=1)
    require_verdict: bool = True
    max_tokens: int | None = None
    temperature: float | None = None

    @model_validator(mode="after")
    def _ensure_messages(self) -> "QuorumRequest":
        if self.panel is not None and len(set(self.panel)) != len(self.panel):
            raise ValueError("panel must not contain duplicate provider names")
        if self.messages:
            return self
        if self.prompt and self.prompt.strip():
            self.messages = [{"role": "user", "content": self.prompt.strip()}]
            return self
        raise ValueError("either non-empty 'messages' or 'prompt' is required")


def create_app(gateway: Gateway | None = None) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if gateway is None:
                set_gateway(None)

    application = FastAPI(title="QuorumGate", version="0.1.0", lifespan=_lifespan)

    def _resolve_gw() -> Gateway:
        return gateway if gateway is not None else get_gateway()

    @application.post("/v1/chat/completions")
    def chat_completions(req: ChatRequest):
        if req.stream:
            raise HTTPException(
                status_code=400,
                detail="streaming (stream=true) is not supported yet; set stream=false",
            )
        t0 = time.monotonic()
        created = int(time.time())
        try:
            res = _resolve_gw().chat(
                req.messages,
                model=req.model,
                route=req.route,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
        except ProviderError as e:
            if e.status == 429:
                hdrs = {"Retry-After": e.retry_after} if e.retry_after else None
                raise HTTPException(status_code=429, detail=str(e)[:300], headers=hdrs)
            raise HTTPException(status_code=502, detail=str(e)[:300])
        except Exception as e:
            raise HTTPException(status_code=502, detail=str(e)[:300])
        elapsed_s = round(time.monotonic() - t0, 4)
        return {
            "id": f"qg-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": created,
            "model": res.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res.text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "quorumgate": {"provider": res.provider, "elapsed_s": elapsed_s},
            },
            "quorumgate": {"provider": res.provider, "attempts": res.attempts},
        }

    @application.post("/v1/quorum")
    def quorum(req: QuorumRequest):
        t0 = time.monotonic()
        gw = _resolve_gw()
        panel = list(dict.fromkeys(req.panel or gw.config.quorum_panel))
        if not panel:
            raise HTTPException(status_code=400, detail="no panel configured")
        qmin = req.quorum_min if req.quorum_min is not None else gw.config.quorum_min
        assert req.messages is not None
        result = ask_quorum(
            gw,
            req.messages,
            panel,
            quorum_min=qmin,
            require_verdict=req.require_verdict,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
        return {
            "verdict": result.verdict,
            "decision": result.decision,
            "consensus_score": result.consensus_score,
            "tally": result.tally,
            "agreement": result.agreement,
            "dissent": result.dissent,
            "elapsed_s": round(time.monotonic() - t0, 4),
            "votes": [
                {
                    "provider": v.provider,
                    "model": v.model,
                    "verdict": v.verdict,
                    "text": v.text,
                    "elapsed_s": round(v.elapsed_s, 4),
                    "error": v.error,
                    "retried": v.retried,
                }
                for v in result.votes
            ],
        }

    @application.get("/v1/models")
    def list_models():
        gw = _resolve_gw()
        data = [{"id": "auto", "object": "model", "owned_by": "quorumgate"}]
        seen = {"auto"}
        for pname, pc in gw.config.providers.items():
            for m in pc.models:
                if m not in seen:
                    seen.add(m)
                    data.append({"id": m, "object": "model", "owned_by": pname})
        return {"object": "list", "data": data}

    @application.get("/healthz")
    def healthz():
        return {"ok": True}

    @application.get("/metrics")
    def metrics():
        return _resolve_gw().telemetry()

    return application


app = create_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="QuorumGate OpenAI-compatible inference gateway")
    parser.add_argument(
        "--config",
        default=os.environ.get("QUORUMGATE_CONFIG", "quorumgate.toml"),
        help="Path to quorumgate.toml configuration file",
    )
    parser.add_argument("--host", default=os.environ.get("QUORUMGATE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("QUORUMGATE_PORT", "8080")))
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    os.environ["QUORUMGATE_CONFIG"] = args.config
    set_gateway(Gateway(load_config(args.config)))
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
