"""Per-provider circuit breaker: N consecutive failures open the breaker,
cooldown expiry half-opens it for one probe, success closes it."""
from __future__ import annotations

import threading
import time


class Breaker:
    def __init__(self, provider: str, threshold: int = 3, cooldown: float = 120.0):
        self.provider = provider
        self.threshold = max(1, threshold)
        self.cooldown_s = cooldown
        self._fails = 0
        self._opened_at: float | None = None
        self._reason: str | None = None
        self._lock = threading.Lock()

    def is_open(self) -> str | None:
        """Return the disable reason while open, None when closed (or half-open probe allowed)."""
        with self._lock:
            if self._opened_at is None:
                return None
            if time.monotonic() - self._opened_at >= self.cooldown_s:
                return None  # half-open: allow one probe
            return self._reason

    def record_failure(self, err: str) -> None:
        with self._lock:
            self._fails += 1
            if self._fails >= self.threshold and self._opened_at is None:
                self._opened_at = time.monotonic()
                self._reason = f"breaker open after {self._fails} failures; last: {err[:120]}"

    def record_success(self) -> None:
        with self._lock:
            self._fails = 0
            self._opened_at = None
            self._reason = None
