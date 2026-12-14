"""Round-robin key rotation with (key, model)-scoped cooldowns.

Cooldowns are scoped per model on purpose: free-tier quotas are per model
family, so a 429 on a large model must not deprioritize the same key for a
small one.
"""
from __future__ import annotations

import email.utils
import re
import threading
import time
from datetime import datetime, timezone

_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", re.IGNORECASE)


def _parse_retry_delay(retry_after: str | None, default_sec: float = 60.0) -> float:
    if not retry_after:
        return default_sec
    raw = str(retry_after).strip()
    if not raw:
        return default_sec
    try:
        val = float(raw)
        return max(0.05, min(600.0, val)) if val > 0 else default_sec
    except ValueError:
        pass
    parts = list(_DURATION_PART_RE.finditer(raw))
    if parts and "".join(m.group(0) for m in parts).replace(" ", "") == raw.replace(" ", ""):
        total = 0.0
        for m in parts:
            amt, unit = float(m.group(1)), m.group(2).lower()
            if unit == "ms":
                total += amt / 1000.0
            elif unit == "s":
                total += amt
            elif unit == "m":
                total += amt * 60.0
            elif unit == "h":
                total += amt * 3600.0
        return max(0.05, min(600.0, total)) if total > 0 else default_sec
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.05, min(600.0, delta)) if delta > 0 else 0.05
    except (TypeError, ValueError, OverflowError):
        return default_sec


class KeyRing:
    def __init__(self, provider: str, keys: list[str]):
        self.provider = provider
        self.keys = list(keys)
        self._rr = 0
        self._cooldown: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def _partition(self, model: str = "", advance_rr: bool = True) -> tuple[list[str], list[str]]:
        if not self.keys:
            return [], []
        now = time.monotonic()
        with self._lock:
            if len(self.keys) == 1:
                rotated = list(self.keys)
            else:
                start = self._rr % len(self.keys)
                rotated = self.keys[start:] + self.keys[:start]
            ready = [k for k in rotated if self._cooldown.get((k, model), 0.0) <= now]
            if advance_rr and len(self.keys) > 1 and ready:
                self._rr += 1
            cooling = sorted(
                (k for k in rotated if self._cooldown.get((k, model), 0.0) > now),
                key=lambda k: self._cooldown.get((k, model), 0.0),
            )
        return ready, cooling

    def ordered(self, model: str = "") -> list[str]:
        """Keys with round-robin start; active keys first, cooling keys appended by wake time."""
        ready, cooling = self._partition(model, advance_rr=True)
        return ready + cooling

    def ready_keys(self, model: str = "") -> list[str]:
        """Active (non-cooling) keys in round-robin order; cooling keys are excluded."""
        ready, _ = self._partition(model, advance_rr=True)
        return ready

    def is_cooling(self, key: str, model: str = "") -> bool:
        now = time.monotonic()
        with self._lock:
            return self._cooldown.get((key, model), 0.0) > now

    def min_cooling_remaining(self, model: str = "") -> float | None:
        """Return seconds until the earliest cooling key for `model` wakes up, or None."""
        now = time.monotonic()
        with self._lock:
            rem = [
                exp - now
                for k in self.keys
                if (exp := self._cooldown.get((k, model), 0.0)) > now
            ]
        return min(rem) if rem else None

    def cooldown(self, key: str, retry_after: str | None = None, default_sec: float = 60.0, model: str = "") -> None:
        delay = _parse_retry_delay(retry_after, default_sec=default_sec)
        with self._lock:
            self._cooldown[(key, model)] = time.monotonic() + delay
