# QuorumGate

Self-hosted, OpenAI-compatible LLM inference gateway with automatic provider failover, per-`(key, model)` API-key rotation, circuit breaking, and multi-model **quorum verification** — one stable local endpoint in front of heterogeneous cloud and self-hosted (`vLLM` / `llama.cpp`) backends.

> **Bring Your Own Keys (BYOK) · Self-Hosted Only:** QuorumGate runs inside your own network or workstation and speaks upstream providers' native APIs using your own environment-injected keys. No hosted proxy, no telemetry, MIT licensed.

## Why

Teams and solo engineers running inference across mixed backends (frontier cloud APIs, rate-limited tiers, and local GPU servers) hit three recurring failures:

- **Provider flakiness** — an upstream `HTTP 429`, `502`/`503`, or timeout stall shouldn't drop the application request.
- **Per-model key limits** — multiple keys per provider need round-robin rotation and `(key, model)`-scoped `Retry-After` cooldowns so a `429` on a large model doesn't block a fast model on the same key.
- **Single-model hallucinations** — high-stakes reviews (code audits, security checks, kernel diagnostics) shouldn't rely on one model's unverified opinion when an independent multi-model quorum can run in parallel.

## Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `POST /v1/chat/completions` | Drop-in OpenAI-compatible chat completions (`stream=false`) with ordered provider cascade, key rotation, and circuit breaker |
| `POST /v1/quorum` | Parallel multi-model panel evaluation returning `CONSENSUS` / `MAJORITY` / `NO_QUORUM`, `consensus_score`, `agreement`, and structured `dissent` |
| `GET /v1/models` | OpenAI-compatible model catalog (`auto` + configured provider models) |
| `GET /healthz` | Liveness check (`{"ok": true}`) |
| `GET /metrics` | Per-provider call counters, last error, `breaker_state` (`closed` / `open` / `half_open`), and `breaker_reason` |

## Deterministic Fault-Injection Benchmark Highlights

Measured over real loopback TCP/HTTP sockets (`127.0.0.1` `uvicorn` client → `QuorumGate` → fault-injecting upstream `uvicorn`, zero external API calls). Full environment metadata and methodology in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md):

| Scenario | Injected Fault | Measured Result |
| :--- | :--- | :--- |
| **A. Baseline Proxy Overhead** | `0 ms` synthetic upstream over loopback HTTP (`TCP_NODELAY` keep-alive) | **`+1.008 ms` p50** / **`+1.250 ms` p95** added HTTP hop (`0.161 ms` in-process router p50); **`262.7 req/s`** sustained |
| **B. Multi-Key `429` Rotation** | 3 BYOK keys on primary (`key-1` & `key-2` return `HTTP 429 Retry-After: 30`) | **`100.0%` (`150/150`)** request success; **`0` wasted retries** on cooled keys; instant backup failover when all 3 keys cool down |
| **C. Outage & Circuit Breaker** | Primary stalls (`95 ms > 60 ms` timeout) + `HTTP 502/503` → trips breaker | **`55.08 ms` mean (`51.60 ms` p50) → `3.20 ms` p50** (**`17.2x` faster** post-trip); **`0` calls** to dead upstream while open (`0.0003 ms` gate skip) |
| **D. Adversarial Split-Quorum** | 3 models (`30/40/50 ms`), rotated `1/3` hallucination & `1/1/1` split | **`100.0%` (`45/45`)** classification accuracy; **`15/15` hallucinations outvoted** with structured dissent; **`70.26 ms` p50** vs `120.0 ms` sequential (**`1.71x` parallel speedup**) |

Reproduce locally anytime (no API keys required):

```bash
uv run python benchmarks/run_chaos_bench.py
```

## Quickstart

### Local (`pip` / `uv`)

```bash
pip install -e ".[dev]"
pytest -v

QUORUMGATE_CONFIG=examples/quorumgate.toml quorumgate --port 8080
```

### Docker Compose

```bash
docker compose up --build -d
curl -s http://127.0.0.1:8080/healthz
```

### Calling the Gateway

```bash
# Standard OpenAI-compatible failover cascade:
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Summarize RFC 9110 retry semantics."}]}'

# Multi-model quorum consensus with structured dissent:
curl -s http://127.0.0.1:8080/v1/quorum \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Audit this SQL query for injection risks: SELECT * FROM users WHERE id = " , "quorum_min": 2}'
```

## Status

Early development (`v0.1.0`), extracted from a self-hosted multi-provider router used daily in production workloads. Solo maintainer.

## License

MIT
