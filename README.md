# QuorumGate

OpenAI-compatible inference gateway that routes requests across cloud and local
LLM providers with automatic failover, API-key rotation, and optional
multi-model *quorum* verification — one stable endpoint in front of unreliable,
rate-limited, or heterogeneous backends.

## Why

Teams running inference on mixed backends (frontier APIs, free-tier keys,
self-hosted models) hit three recurring problems:

- **Provider flakiness** — a 429/5xx from one provider shouldn't fail the user request.
- **Key limits** — multiple keys per provider need rotation and per-key quota awareness.
- **Answer quality** — a single model's answer is taken on faith; there is no
  cheap way to cross-check high-stakes output against a second model.

QuorumGate addresses all three in one proxy: it speaks the OpenAI
`/v1/chat/completions` schema upstream and downstream, falls back through a
configured provider cascade, rotates keys round-robin, and can require
agreement between independent models before returning an answer.

## Status

Early development, extracted from a production self-hosted router. Solo
maintainer. Interfaces are not stable yet.

## Features

- OpenAI-compatible HTTP API (FastAPI)
- Provider cascade with per-provider timeouts and error-code-aware failover
- Round-robin key rotation per provider
- Quorum mode: same prompt to N models, consensus scoring, structured dissent
- Local-model friendly (points at any OpenAI-schema endpoint, e.g. vLLM/llama.cpp)

## Quickstart (once packaged)

```bash
pip install quorumgate
QUORUMGATE_CONFIG=quorumgate.toml uvicorn quorumgate.server:app --port 8080
```

## License

MIT
