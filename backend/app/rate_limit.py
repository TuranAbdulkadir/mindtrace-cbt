"""Session-token and global sliding-window rate limiters (single-worker safe)."""

import time
from collections import defaultdict, deque
from threading import Lock


class SessionRateLimiter:
    """Sliding-window rate limiter keyed by verified session_id + global ceiling."""

    def __init__(
        self,
        max_requests: int = 15,
        window_seconds: int = 60,
        global_max_requests: int = 120,
        global_window_seconds: int = 60,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.global_max_requests = global_max_requests
        self.global_window_seconds = global_window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._global_hits: deque[float] = deque()
        self._lock = Lock()

    def allow(self, session_id: str) -> tuple[bool, str]:
        """Return (allowed, reason) checking both per-session and global limits."""
        now = time.monotonic()
        sess_cutoff = now - self.window_seconds
        glob_cutoff = now - self.global_window_seconds
        with self._lock:
            while self._global_hits and self._global_hits[0] < glob_cutoff:
                self._global_hits.popleft()
            if len(self._global_hits) >= self.global_max_requests:
                return False, "global_rate_limit"

            q = self._hits[session_id]
            while q and q[0] < sess_cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False, "session_rate_limit"

            q.append(now)
            self._global_hits.append(now)
            return True, "ok"
