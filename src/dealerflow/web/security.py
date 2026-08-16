"""Authentication, CSRF, and rate limiting.

Deliberately dependency-free crypto
-----------------------------------
Password hashing uses :func:`hashlib.scrypt` from the standard library rather than pulling in
``passlib`` or ``argon2-cffi``. scrypt is memory-hard, ships with CPython, and needs no
compilation — which matters for a project whose whole premise is "runs on your machine in five
years without a toolchain". The parameters below (N=2^15, r=8, p=1) are the interactive-login
tier from the scrypt paper and take ~100 ms per verification, which is the point.

Threat model
------------
This is a single-operator tool that may sit on a public VPS. It defends against:

* **Drive-by discovery** — the whole app requires a session; there is no anonymous surface
  except the login page and ``/healthz``.
* **Credential stuffing / brute force** — per-IP login throttling with exponential backoff.
* **CSRF** — every state-changing POST requires a token bound to the session.
* **Provider abuse via your own server** — refresh actions are rate limited so a user (or a
  bot with a session) cannot turn your VPS into a scraper hammering CBOE's free CDN.
* **XSS escalation** — a strict CSP with no inline scripts and locally-served assets, so a
  content injection cannot pull in remote code.

It does NOT attempt multi-tenancy, per-user data isolation, or roles. There is one operator.
If you need more than that, this is the wrong layer to bolt it onto.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..logging_setup import get_logger

__all__ = [
    "SECURITY_HEADERS",
    "LoginThrottle",
    "RateLimiter",
    "csrf_matches",
    "generate_password_hash_cli",
    "hash_password",
    "new_csrf_token",
    "verify_password",
]

log = get_logger(__name__)

# scrypt parameters: interactive-login tier. Raising N raises both cost and memory linearly.
_SCRYPT_N = 2**15
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SALT_BYTES = 16

_HASH_PREFIX = "scrypt"


def hash_password(password: str) -> str:
    """Hash a password into a self-describing ``scrypt$N$r$p$salt$digest`` string.

    The parameters are embedded so a future change to the cost factors does not invalidate
    existing hashes — :func:`verify_password` reads them back out of the stored value.
    """
    if not password:
        raise ValueError("password must not be empty")
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
        maxmem=_SCRYPT_N * _SCRYPT_R * 2 * 64 + 1024 * 1024,
    )
    return "$".join(
        [
            _HASH_PREFIX,
            str(_SCRYPT_N),
            str(_SCRYPT_R),
            str(_SCRYPT_P),
            base64.b64encode(salt).decode("ascii"),
            base64.b64encode(digest).decode("ascii"),
        ]
    )


def verify_password(password: str, stored: str) -> bool:
    """Constant-time verification against a stored hash. Never raises on malformed input."""
    if not password or not stored:
        return False
    try:
        prefix, n_raw, r_raw, p_raw, salt_b64, digest_b64 = stored.split("$")
        if prefix != _HASH_PREFIX:
            return False
        n, r, p = int(n_raw), int(r_raw), int(p_raw)
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
    except (ValueError, TypeError):
        log.warning("stored password hash is malformed; refusing to authenticate")
        return False

    try:
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
            maxmem=n * r * 2 * 64 + 1024 * 1024,
        )
    except ValueError:
        return False
    return hmac.compare_digest(candidate, expected)


def generate_password_hash_cli(password: str) -> str:
    """Convenience wrapper used by ``dealerflow hash-password``."""
    return hash_password(password)


# --------------------------------------------------------------------------- CSRF
def new_csrf_token() -> str:
    """A fresh CSRF token. Stored in the session and echoed in every form."""
    return secrets.token_urlsafe(32)


def csrf_matches(session_token: Optional[str], submitted: Optional[str]) -> bool:
    """Constant-time comparison of the session token against a submitted one."""
    if not session_token or not submitted:
        return False
    return hmac.compare_digest(session_token, submitted)


# --------------------------------------------------------------------------- rate limiting
@dataclass
class RateLimiter:
    """Fixed-window rate limiter, keyed by an arbitrary string.

    In-memory and per-process, which is the correct scope here: this app runs as a single
    uvicorn process behind nginx. If you ever scale to multiple workers, move this to Redis —
    but note that the refresh limit exists to protect the *upstream provider*, so a per-process
    limit with N workers means N times the traffic. Run one worker, or share the state.
    """

    max_events: int
    window_seconds: float
    _events: Dict[str, List[float]] = field(default_factory=dict)

    def check(self, key: str) -> Tuple[bool, float]:
        """Return ``(allowed, seconds_until_next_allowed)``. Records the event when allowed."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        events = [t for t in self._events.get(key, []) if t > cutoff]

        if len(events) >= self.max_events:
            self._events[key] = events
            retry_after = max(0.0, events[0] + self.window_seconds - now)
            return False, retry_after

        events.append(now)
        self._events[key] = events
        return True, 0.0

    def reset(self, key: Optional[str] = None) -> None:
        if key is None:
            self._events.clear()
        else:
            self._events.pop(key, None)


@dataclass
class LoginThrottle:
    """Exponential backoff on failed logins, per key (usually the client IP).

    Failure 1-2 are free (typos happen). From the third, the lockout doubles: 2s, 4s, 8s …
    capped at ``max_delay``. Successful login clears the counter.
    """

    free_attempts: int = 2
    base_delay: float = 2.0
    max_delay: float = 300.0
    _failures: Dict[str, int] = field(default_factory=dict)
    _blocked_until: Dict[str, float] = field(default_factory=dict)

    def blocked_for(self, key: str) -> float:
        """Seconds remaining before ``key`` may attempt again. 0 means allowed."""
        until = self._blocked_until.get(key)
        if until is None:
            return 0.0
        remaining = float(until) - time.monotonic()
        if remaining <= 0:
            self._blocked_until.pop(key, None)
            return 0.0
        return remaining

    def record_failure(self, key: str) -> float:
        """Register a failed attempt and return the resulting lockout in seconds."""
        count = self._failures.get(key, 0) + 1
        self._failures[key] = count
        if count <= self.free_attempts:
            return 0.0
        delay = float(
            min(self.base_delay * (2 ** (count - self.free_attempts - 1)), self.max_delay)
        )
        self._blocked_until[key] = time.monotonic() + delay
        log.warning("login throttled for %s: %d failures, %.0fs lockout", key, count, delay)
        return delay

    def record_success(self, key: str) -> None:
        self._failures.pop(key, None)
        self._blocked_until.pop(key, None)


# --------------------------------------------------------------------------- headers
#: Response headers applied to every response.
#:
#: The CSP allows no inline scripts and no remote origins, which is why the front-end assets are
#: vendored locally rather than pulled from a CDN. ``style-src`` permits inline styles because
#: ECharts sets them on canvas containers at runtime; scripts have no such exception.
SECURITY_HEADERS: Dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src 'self'; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=(), interest-cohort=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}
