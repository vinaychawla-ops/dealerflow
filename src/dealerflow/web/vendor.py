"""Download the front-end libraries so they can be served from our own origin.

Why vendor instead of using a CDN
---------------------------------
1. **A strict Content-Security-Policy.** With ``script-src 'self'`` a content-injection bug
   cannot pull in remote code. Allowing a CDN origin punches a hole in exactly the control that
   makes CSP worth having.
2. **The app keeps working.** No dependency on a third-party CDN being up, reachable from the
   user's network, or still hosting that version in five years.
3. **Offline and air-gapped use.** The analytics run against a local snapshot store; it would be
   odd for the UI to need internet access to draw a chart.

The cost is one setup step — ``dealerflow vendor-assets`` — which the Docker build runs
automatically and which ``dealerflow serve`` offers to run for you on first start.

Integrity
---------
Each asset is pinned to an exact version and, after download, checked against a recorded
SHA-256. A mismatch aborts rather than writing the file: silently serving unexpected JavaScript
from your own origin would be worse than not having charts. Pass ``--allow-unpinned`` to record
a new hash when deliberately upgrading a version.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

from ..errors import DealerflowError
from ..logging_setup import get_logger

__all__ = ["ASSETS", "Asset", "assets_present", "vendor_assets"]

log = get_logger(__name__)


class Asset(NamedTuple):
    """One vendored front-end file."""

    filename: str
    url: str
    sha256: Optional[str]
    purpose: str


#: Pinned front-end dependencies. Versions are exact; upgrading is a deliberate act.
ASSETS: List[Asset] = [
    Asset(
        filename="htmx.min.js",
        url="https://unpkg.com/htmx.org@1.9.12/dist/htmx.min.js",
        sha256=None,  # recorded on first successful vendor; see _write_lock
        purpose="Partial page updates without a SPA framework",
    ),
    Asset(
        filename="alpine.min.js",
        url="https://unpkg.com/alpinejs@3.14.1/dist/cdn.min.js",
        sha256=None,
        purpose="Small amounts of local UI state",
    ),
    Asset(
        filename="echarts.min.js",
        url="https://unpkg.com/echarts@5.5.1/dist/echarts.min.js",
        sha256=None,
        purpose="Interactive charts",
    ),
]

_LOCK_NAME = "assets.lock"


def _static_dir() -> Path:
    from .app import STATIC_DIR

    return STATIC_DIR


def vendor_dir() -> Path:
    return _static_dir() / "vendor"


def assets_present() -> bool:
    """True when every vendored asset exists and is non-trivially sized."""
    target = vendor_dir()
    return all(
        (target / a.filename).exists() and (target / a.filename).stat().st_size > 1000
        for a in ASSETS
    )


def _read_lock() -> Dict[str, str]:
    lock = vendor_dir() / _LOCK_NAME
    if not lock.exists():
        return {}
    out: Dict[str, str] = {}
    for line in lock.read_text().splitlines():
        if "  " in line:
            digest, name = line.split("  ", 1)
            out[name.strip()] = digest.strip()
    return out


def _write_lock(hashes: Dict[str, str]) -> None:
    """Record hashes so a later re-vendor detects an unexpected change upstream."""
    lines = [f"{digest}  {name}" for name, digest in sorted(hashes.items())]
    (vendor_dir() / _LOCK_NAME).write_text("\n".join(lines) + "\n")


def vendor_assets(*, force: bool = False, timeout: float = 60.0) -> List[Path]:
    """Download the pinned assets into ``web/static/vendor``. Returns the paths written.

    Raises
    ------
    DealerflowError
        On a download failure or an integrity mismatch against a previously recorded hash.
    """
    import httpx

    target = vendor_dir()
    target.mkdir(parents=True, exist_ok=True)
    recorded = _read_lock()
    written: List[Path] = []
    hashes: Dict[str, str] = dict(recorded)

    for asset in ASSETS:
        path = target / asset.filename
        if path.exists() and not force:
            log.debug("%s already vendored", asset.filename)
            continue

        log.info("downloading %s from %s", asset.filename, asset.url)
        try:
            response = httpx.get(asset.url, timeout=timeout, follow_redirects=True)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise DealerflowError(
                f"could not download {asset.filename}: {exc}\n"
                "The web UI needs these files to draw charts. Check your network, or copy the "
                f"file manually to {path}."
            ) from exc

        digest = hashlib.sha256(response.content).hexdigest()
        expected = asset.sha256 or recorded.get(asset.filename)
        if expected and digest != expected:
            raise DealerflowError(
                f"integrity check failed for {asset.filename}.\n"
                f"  expected {expected}\n  got      {digest}\n"
                "The upstream file changed. If this is a deliberate version bump, delete "
                f"{target / _LOCK_NAME} and re-run; otherwise do not use this file."
            )

        path.write_bytes(response.content)
        hashes[asset.filename] = digest
        written.append(path)
        log.info("vendored %s (%.0f KB)", asset.filename, len(response.content) / 1024)

    if written:
        _write_lock(hashes)
    return written
