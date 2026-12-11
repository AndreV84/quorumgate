"""Quorum: run one prompt across an independent-model panel and tally verdicts.

Ported semantics from the production router: concurrent members, VERDICT-line
extraction, degenerate-output detection with one feedback retry, consensus
threshold. Panel members are gateway route names; each runs with fallback
disabled so a vote really is an independent model's opinion.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .router import Gateway

# Closed verdict whitelist, ported verbatim from the production router: any
# other leading word is not a verdict, it is prose.
_VERDICT_TOKEN_RE = (
    r"APPROVABLE|APPROVE|APPROVED|REVISE|MINOR(?:[_\s-]?EDIT)?|OK|FAIL|REJECT|BLOCK|"
    r"PASSABLE|ACCURATE|INACCURATE|INCORRECT|CORRECT|SOUND|GOOD|FINE|VALID|PASS|"
    r"NEEDS[_\s-]?WORK|HAS[_\s-]?ISSUES|UNSAFE|NITPICKS?|POLISH"
)
_VERDICT_ALIASES = {
    "YES": "OK",
    "NO": "REVISE",
    "GOOD": "OK",
    "BAD": "REVISE",
    "PASS": "OK",
    "SHIPPED": "APPROVABLE",
    "NEEDS_WORK": "REVISE",
    "NEEDS_EDIT": "MINOR_EDIT",
}


@dataclass
class Vote:
    provider: str
    model: str
    text: str
    verdict: str
    elapsed_s: float
    error: str | None = None
    retried: bool = False


@dataclass
class QuorumResult:
    verdict: str  # CONSENSUS | MAJORITY | NO_QUORUM
    votes: list[Vote] = field(default_factory=list)
    tally: dict[str, int] = field(default_factory=dict)
    agreement: list[str] = field(default_factory=list)


def extract_verdict(text: str) -> str:
    if not text:
        return "UNKNOWN"
    head = "\n".join(text.strip().splitlines()[:8])
    m = re.search(
        rf"(?:\*\*)?\b(?:VERDICT|DECISION|STATUS)(?:\*\*)?\s*[:\-]\s*(?:\*\*)?\s*({_VERDICT_TOKEN_RE})\b",
        head,
        re.IGNORECASE,
    ) or re.match(rf"^\s*(?:[-*]\s*)?(?:\*\*)?({_VERDICT_TOKEN_RE})\b", head)
    if not m:
        return "UNKNOWN"
    tok = re.sub(r"[\s-]+", "_", m.group(1).upper())
    if tok in ("APPROVE", "APPROVED", "APPROVABLE"):
        return "APPROVABLE"
    if tok == "OK":
        return "OK"
    if tok in ("MINOR", "MINOR_EDIT"):
        return "MINOR_EDIT"
    if tok in ("REVISE", "FAIL", "REJECT", "BLOCK"):
        return "REVISE"
    return _VERDICT_ALIASES.get(tok, tok)


def _degenerate_reason(text: str, require_verdict: bool) -> str | None:
    txt = (text or "").strip()
    if not txt:
        return "empty response"
    if len(txt) < 25:
        return f"truncated fragment ({len(txt)} chars)"
    if require_verdict and "verdict" not in txt.lower():
        return "missing VERDICT line"
    return None


_FEEDBACK_TMPL = (
    "{prompt}\n\nFEEDBACK ON YOUR PREVIOUS ATTEMPT: it was unusable ({reason}). "
    'You wrote: "{excerpt}". Follow the exact output contract, output ONLY the '
    "final answer, and do not narrate reasoning or stop early."
)


def ask_quorum(
    gateway: Gateway,
    messages: list[dict],
    panel: list[str],
    quorum_min: int = 2,
    require_verdict: bool = True,
    max_tokens: int | None = None,
    temperature: float | None = None,
    max_workers: int | None = None,
) -> QuorumResult:
    def _run_one(provider: str) -> Vote:
        t0 = time.monotonic()
        try:
            res = gateway.chat(messages, route=[provider], max_tokens=max_tokens, temperature=temperature)
        except Exception as e:  # provider failed entirely
            return Vote(provider=provider, model="", text="", verdict="ERROR", elapsed_s=time.monotonic() - t0, error=str(e)[:200])
        txt = res.text.strip()
        verdict = extract_verdict(txt)
        bad = _degenerate_reason(txt, require_verdict)
        if bad:
            # One retry with explicit feedback (mirrors the production router rule).
            try:
                retry_msgs = messages + [
                    {"role": "user", "content": _FEEDBACK_TMPL.format(prompt="[previous answer above]", reason=bad, excerpt=" ".join(txt.split())[:160])}
                ]
                res2 = gateway.chat(retry_msgs, route=[provider], max_tokens=max_tokens, temperature=temperature)
                txt2 = res2.text.strip()
                if not _degenerate_reason(txt2, require_verdict):
                    txt, verdict = txt2, extract_verdict(txt2)
                    return Vote(provider=provider, model=res.model, text=txt, verdict=verdict,
                                elapsed_s=time.monotonic() - t0, retried=True)
            except Exception:
                pass  # keep the first (degenerate) attempt
        return Vote(provider=provider, model=res.model, text=txt, verdict=verdict, elapsed_s=time.monotonic() - t0)

    workers = max_workers or max(1, len(panel))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        votes = list(ex.map(_run_one, panel))

    tally: dict[str, int] = {}
    for v in votes:
        if v.verdict not in ("ERROR", "UNKNOWN"):
            tally[v.verdict] = tally.get(v.verdict, 0) + 1
    usable = sum(tally.values())
    top = max(tally.items(), key=lambda kv: kv[1]) if tally else ("NO_QUORUM", 0)
    agreeing = [v.provider for v in votes if v.verdict == top[0]]
    total = len(votes)
    if usable and top[1] == total:
        verdict = "CONSENSUS"  # every panel member (none errored) agrees
    elif usable and top[1] >= quorum_min:
        verdict = "MAJORITY"  # threshold met, but some member dissented or errored
    else:
        verdict = "NO_QUORUM"
    return QuorumResult(verdict=verdict, votes=votes, tally=tally, agreement=agreeing)
