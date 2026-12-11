"""Round-robin key rotation with (key, model)-scoped cooldowns.

Cooldowns are scoped per model on purpose: free-tier quotas are per model
family, so a 429 on a large model must not deprioritize the same key for a
small one.
"""
from __future__ import annotations

import threading
import time


class KeyRing:
    def __init__(self, provider: str, keys: list[str]):
        self.provider = provider
        self.keys = list(keys)
        self._rr = 0
        self._cooldown: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def ordered(self, model: str = "") -> list[str]:
        """Keys with round-robin start; active keys first, cooling keys appended by wake time."""
        if len(self.keys) <= 1:
            return list(self.keys)
        now = time.monotonic()
        with self._lock:
            start = self._rr % len(self.keys)
            self._rr += 1
            rotated = self.keys[start:] + self.keys[:start]
        ready = [k for k in rotated if self._cooldown.get((k, model), 0.0) <= now]
        cooling = sorted(
            (k for k in rotated if self._cooldown.get((k, model), 0.0) > now),
            key=lambda k: self._cooldown.get((k, model), 0.0),
        )
        return ready + cooling

    def cooldown(self, key: str, retry_after: str | None = None, default_sec: float = 60.0, model: str = "") -> None:
        delay = default_sec
        if retry_after:
            try:
                delay = max(5.0, min(600.0, float(str(retry_after).strip())))
            except ValueError:
                pass
        with self._lock:
            self._cooldown[(key, model)] = time.monotonic() + delay
