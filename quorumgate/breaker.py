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
        self._probing = False
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        """Read-only state: 'closed', 'open', or 'half_open'."""
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if time.monotonic() - self._opened_at >= self.cooldown_s:
                return "half_open"
            return "open"

    def is_open(self) -> str | None:
        """Pure inspection: return disable reason while open (or probe busy), None when closed/half-open."""
        with self._lock:
            if self._opened_at is None:
                return None
            if time.monotonic() - self._opened_at >= self.cooldown_s:
                if self._probing:
                    return f"breaker half-open (probe in flight); {self._reason}"
                return None  # half-open: ready for one probe
            return self._reason

    def before_call(self) -> str | None:
        """Gate an outbound call: allow when closed, or claim the single half-open probe slot."""
        with self._lock:
            if self._opened_at is None:
                return None
            if time.monotonic() - self._opened_at >= self.cooldown_s:
                if self._probing:
                    return f"breaker half-open (probe in flight); {self._reason}"
                self._probing = True
                return None
            return self._reason

    def record_failure(self, err: str) -> None:
        with self._lock:
            self._fails += 1
            self._probing = False
            if self._fails >= self.threshold:
                self._opened_at = time.monotonic()
                self._reason = f"breaker open after {self._fails} failures; last: {err[:120]}"

    def release_probe(self) -> None:
        """Release an in-flight half-open probe slot without tripping or closing the breaker (e.g. on 429)."""
        with self._lock:
            self._probing = False

    def record_success(self) -> None:
        with self._lock:
            self._fails = 0
            self._opened_at = None
            self._reason = None
            self._probing = False
