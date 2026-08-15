"""Fixture provider: load a chain from a local file instead of the network.

Three uses, all important:

1. **Tests.** The suite must not depend on a live feed, so parser and analytics tests run
   against committed fixtures.
2. **Offline development.** Work on the analytics on a plane, or reproduce a bug from a
   colleague's exact chain.
3. **Replay.** Point it at any snapshot exported from the store to recompute historical
   analytics with today's code.

Accepted formats
----------------
* A raw CBOE JSON payload (exactly as the CDN returns it) — parsed by
  :class:`~dealerflow.providers.cboe.CboeProvider`, so the fixture tests the real parser.
* A CSV with the canonical contract columns plus ``underlying``/``spot`` metadata columns
  or a sidecar ``.meta.json``.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd

from ..errors import ProviderError, ValidationError
from ..marketcal import UTC, now_utc
from ..models import ChainSnapshot, validate_contracts

__all__ = ["FixtureProvider", "load_fixture"]


class FixtureProvider:
    """Load chains from disk. ``path`` may be a file or a directory of ``{SYMBOL}.json``."""

    name = "fixture"

    def __init__(self, path: Optional[Union[str, Path]] = None) -> None:
        if path is None:
            raise ProviderError("FixtureProvider requires a path to a fixture file or directory")
        self.path = Path(path).expanduser()

    def fetch_chain(self, underlying: str) -> ChainSnapshot:
        target = self.path
        if target.is_dir():
            symbol = underlying.strip().upper()
            for candidate in (
                target / f"{symbol}.json",
                target / f"{symbol.lower()}.json",
                target / f"{symbol}.csv",
                target / f"{symbol.lower()}.csv",
            ):
                if candidate.exists():
                    target = candidate
                    break
            else:
                raise ProviderError(f"no fixture for {underlying} in {self.path}")
        return load_fixture(target, underlying=underlying)

    def fetch_spot(self, symbol: str) -> Optional[float]:
        return None


def load_fixture(path: Union[str, Path], *, underlying: Optional[str] = None) -> ChainSnapshot:
    """Load a snapshot from a JSON or CSV fixture."""
    p = Path(path).expanduser()
    if not p.exists():
        raise ProviderError(f"fixture not found: {p}")

    if p.suffix.lower() == ".json":
        return _load_json(p, underlying)
    if p.suffix.lower() == ".csv":
        return _load_csv(p, underlying)
    raise ProviderError(f"unsupported fixture format: {p.suffix} (expected .json or .csv)")


def _load_json(path: Path, underlying: Optional[str]) -> ChainSnapshot:
    payload: Dict[str, Any] = json.loads(path.read_text())

    # Raw CBOE payload -> reuse the real parser so fixtures exercise production code.
    if "data" in payload and isinstance(payload["data"], dict) and "options" in payload["data"]:
        from .cboe import CboeProvider, _first_positive, _parse_feed_timestamp

        data = payload["data"]
        frame = CboeProvider._parse_options(data["options"])
        spot = _first_positive(data.get("current_price"), data.get("close"))
        if spot is None:
            raise ValidationError(f"fixture {path.name} has no usable underlying price")
        symbol = underlying or str(payload.get("symbol") or data.get("symbol") or "UNKNOWN")
        return ChainSnapshot(
            underlying=symbol.upper().lstrip("^").lstrip("_"),
            spot=spot,
            as_of=_parse_feed_timestamp(payload.get("timestamp")),
            source="fixture",
            contracts=validate_contracts(frame, strict=False),
            meta={"fixture": str(path), "original_source": "cboe"},
        )

    # dealerflow's own export format
    if "contracts" in payload:
        frame = pd.DataFrame(payload["contracts"])
        as_of_raw = payload.get("as_of")
        as_of = (
            dt.datetime.fromisoformat(as_of_raw).astimezone(UTC)
            if isinstance(as_of_raw, str)
            else now_utc()
        )
        return ChainSnapshot(
            underlying=str(underlying or payload.get("underlying") or "UNKNOWN").upper(),
            spot=float(payload["spot"]),
            as_of=as_of,
            source="fixture",
            contracts=validate_contracts(frame, strict=False),
            meta={"fixture": str(path), "original_source": payload.get("source")},
        )

    raise ValidationError(f"fixture {path.name}: unrecognised JSON structure")


def _load_csv(path: Path, underlying: Optional[str]) -> ChainSnapshot:
    frame = pd.read_csv(path)
    meta_path = path.with_suffix(".meta.json")
    meta: Dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    spot = meta.get("spot")
    if spot is None and "spot" in frame.columns:
        spot = float(frame["spot"].iloc[0])
    if spot is None:
        raise ValidationError(
            f"fixture {path.name}: no spot price. Add a 'spot' column or a "
            f"{meta_path.name} sidecar."
        )

    symbol = underlying or meta.get("underlying")
    if symbol is None and "underlying" in frame.columns:
        symbol = str(frame["underlying"].iloc[0])
    if symbol is None:
        raise ValidationError(f"fixture {path.name}: no underlying symbol")

    as_of_raw = meta.get("as_of")
    as_of = (
        dt.datetime.fromisoformat(as_of_raw).astimezone(UTC)
        if isinstance(as_of_raw, str)
        else now_utc()
    )

    return ChainSnapshot(
        underlying=str(symbol).upper(),
        spot=float(spot),
        as_of=as_of,
        source="fixture",
        contracts=validate_contracts(frame, strict=False),
        meta={"fixture": str(path), **meta},
    )
