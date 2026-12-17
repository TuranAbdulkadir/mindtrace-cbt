"""Server-signed short-lived HMAC session tokens and constant-time presenter PIN guard."""

import hashlib
import hmac
import secrets
import time
from threading import Lock


def issue_session_token(secret: str, ttl_seconds: int) -> tuple[str, str, int]:
    """Mint a short-lived server-signed token: '<session_id>.<exp>.<sig>'."""
    session_id = f"sess-{secrets.token_urlsafe(12)}"
    exp = int(time.time()) + ttl_seconds
    payload = f"{session_id}.{exp}".encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    token = f"{session_id}.{exp}.{sig}"
    return session_id, token, exp


def verify_session_token(token: str, secret: str) -> str | None:
    """Verify HMAC signature and expiry. Returns session_id or None."""
    parts = token.split(".")
    if len(parts) != 3:
        return None
    session_id, exp_str, sig = parts
    if not session_id or not exp_str.isdigit() or not sig:
        return None
    if int(exp_str) < int(time.time()):
        return None
    payload = f"{session_id}.{exp_str}".encode("utf-8")
    expected_sig = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    return session_id


class PresenterPinGuard:
    """Constant-time presenter PIN verification with failure lockout."""

    def __init__(self, max_failures: int = 5, lockout_seconds: int = 60) -> None:
        self.max_failures = max_failures
        self.lockout_seconds = lockout_seconds
        self._failures = 0
        self._locked_until = 0.0
        self._lock = Lock()

    def verify(self, provided_pin: str | None, expected_pin: str) -> tuple[bool, bool]:
        """Return (is_valid, is_locked_out)."""
        now = time.monotonic()
        with self._lock:
            if now < self._locked_until:
                return False, True
            is_valid = bool(provided_pin) and hmac.compare_digest(
                provided_pin.encode("utf-8"),
                expected_pin.encode("utf-8"),
            )
            if is_valid:
                self._failures = 0
                return True, False
            self._failures += 1
            if self._failures >= self.max_failures:
                self._locked_until = now + self.lockout_seconds
                self._failures = 0
                return False, True
            return False, False
