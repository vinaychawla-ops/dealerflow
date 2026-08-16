"""Snapshot store: SQLite for structure, optional Parquet for bulk chains.

Why persist at all?
-------------------
A one-shot script tells you today's exposure. A *monitor* tells you what changed — and every
genuinely useful dealer-flow observation is a difference:

* day-over-day open-interest change (what did customers actually add?)
* how the zero-gamma level has migrated over the cycle
* whether net vanna is building or bleeding off into expiration
* what the book looked like the last time the market was here

None of that is computable from a live fetch alone, so **every fetch is persisted before
analytics run**. Snapshots are immutable and content-addressed by
``(underlying, source, as_of)``; re-fetching the same delayed data is idempotent.

Schema
------
``snapshots``
    One row per fetched chain: provenance, spot, contract count, JSON metadata.
``contracts``
    The chain itself, keyed to a snapshot. This is the bulk table (~30k rows per SPX fetch).
``metrics``
    Computed scalars per snapshot (net GEX, key levels, regime, ...) in a tall
    ``(snapshot_id, name, value)`` shape so adding a metric never needs a migration.
``alerts``
    Fired alerts, for deduplication and audit.

The tall ``metrics`` table is a deliberate trade: slightly awkward to query, but it means
new analytics never require schema changes, which matters for a tool meant to be extended.

Parquet mirror
--------------
When ``pyarrow`` is installed and ``parquet_dir`` is configured, each chain is also written
to ``{parquet_dir}/{underlying}/{date}/{source}_{time}.parquet``. SQLite is authoritative;
Parquet exists because loading 400 days of SPX chains into pandas is far faster from
columnar files, and because it is the format any downstream research notebook wants.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import pandas as pd

from .errors import StoreError
from .logging_setup import get_logger
from .marketcal import UTC
from .models import ChainSnapshot, validate_contracts

__all__ = ["SnapshotStore"]

log = get_logger(__name__)

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_info (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    underlying   TEXT    NOT NULL,
    source       TEXT    NOT NULL,
    as_of        TEXT    NOT NULL,          -- ISO-8601 UTC
    trade_date   TEXT    NOT NULL,          -- US/Eastern session date
    spot         REAL    NOT NULL,
    n_contracts  INTEGER NOT NULL,
    total_oi     REAL    NOT NULL,
    meta_json    TEXT    NOT NULL DEFAULT '{}',
    created_at   TEXT    NOT NULL,
    UNIQUE (underlying, source, as_of)
);
CREATE INDEX IF NOT EXISTS ix_snapshots_lookup
    ON snapshots (underlying, trade_date, source);

CREATE TABLE IF NOT EXISTS contracts (
    snapshot_id     INTEGER NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    contract_symbol TEXT,
    expiry          TEXT    NOT NULL,
    strike          REAL    NOT NULL,
    opt_type        TEXT    NOT NULL,
    open_interest   REAL,
    volume          REAL,
    iv              REAL,
    bid             REAL,
    ask             REAL,
    last            REAL,
    vendor_delta    REAL,
    vendor_gamma    REAL
);
CREATE INDEX IF NOT EXISTS ix_contracts_snapshot ON contracts (snapshot_id);
CREATE INDEX IF NOT EXISTS ix_contracts_key ON contracts (snapshot_id, expiry, strike, opt_type);

CREATE TABLE IF NOT EXISTS metrics (
    snapshot_id INTEGER NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    name        TEXT    NOT NULL,
    value       REAL,
    text_value  TEXT,
    PRIMARY KEY (snapshot_id, name)
);

CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id INTEGER REFERENCES snapshots(id) ON DELETE SET NULL,
    underlying  TEXT NOT NULL,
    rule        TEXT NOT NULL,
    severity    TEXT NOT NULL,
    message     TEXT NOT NULL,
    payload     TEXT NOT NULL DEFAULT '{}',
    fired_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_alerts_dedup ON alerts (underlying, rule, fired_at);
"""


class SnapshotStore:
    """SQLite-backed snapshot store with an optional Parquet mirror.

    Safe for a long-running ``watch`` loop: WAL journaling is enabled, connections are
    short-lived, and writes are transactional per snapshot.
    """

    def __init__(
        self,
        path: Path,
        *,
        parquet_dir: Optional[Path] = None,
    ) -> None:
        self.path = Path(path).expanduser()
        self.parquet_dir = Path(parquet_dir).expanduser() if parquet_dir else None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------ plumbing
    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured connection, committing on success."""
        try:
            conn = sqlite3.connect(str(self.path), timeout=30.0)
        except sqlite3.Error as exc:
            raise StoreError(f"could not open store at {self.path}: {exc}") from exc
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise StoreError(f"store operation failed: {exc}") from exc
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(_SCHEMA)
            row = conn.execute("SELECT version FROM schema_info LIMIT 1").fetchone()
            if row is None:
                conn.execute("INSERT INTO schema_info (version) VALUES (?)", (SCHEMA_VERSION,))
            elif int(row["version"]) != SCHEMA_VERSION:
                raise StoreError(
                    f"store at {self.path} has schema version {row['version']}, this build "
                    f"expects {SCHEMA_VERSION}. Move the file aside or migrate it."
                )

    # ------------------------------------------------------------------ writing
    def save_snapshot(self, snapshot: ChainSnapshot, *, mirror_parquet: bool = True) -> int:
        """Persist a snapshot and its contracts. Returns the snapshot id.

        Idempotent on ``(underlying, source, as_of)``: re-saving the same delayed payload
        returns the existing id without duplicating rows. That matters because a delayed
        feed publishes the same timestamp for up to 15 minutes, and a 5-minute watch
        interval would otherwise triple-count it.
        """
        as_of = snapshot.as_of.astimezone(UTC).isoformat()
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT id FROM snapshots WHERE underlying=? AND source=? AND as_of=?",
                (snapshot.underlying, snapshot.source, as_of),
            ).fetchone()
            if existing is not None:
                log.debug(
                    "snapshot already stored (id=%s, %s @ %s)",
                    existing["id"],
                    snapshot.underlying,
                    as_of,
                )
                return int(existing["id"])

            cursor = conn.execute(
                """
                INSERT INTO snapshots
                    (underlying, source, as_of, trade_date, spot, n_contracts, total_oi,
                     meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.underlying,
                    snapshot.source,
                    as_of,
                    snapshot.trade_date().isoformat(),
                    float(snapshot.spot),
                    len(snapshot.contracts),
                    float(snapshot.total_open_interest),
                    json.dumps(snapshot.meta, default=str),
                    dt.datetime.now(tz=UTC).isoformat(),
                ),
            )
            snapshot_id = int(cursor.lastrowid or 0)

            df = snapshot.contracts
            rows: Sequence[Any] = [
                (
                    snapshot_id,
                    r.contract_symbol,
                    _iso(r.expiry),
                    float(r.strike),  # type: ignore[arg-type]
                    r.opt_type,
                    _f(r.open_interest),
                    _f(r.volume),
                    _f(r.iv),
                    _f(r.bid),
                    _f(r.ask),
                    _f(r.last),
                    _f(r.vendor_delta),
                    _f(r.vendor_gamma),
                )
                for r in df.itertuples(index=False)
            ]
            conn.executemany(
                """
                INSERT INTO contracts
                    (snapshot_id, contract_symbol, expiry, strike, opt_type, open_interest,
                     volume, iv, bid, ask, last, vendor_delta, vendor_gamma)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        if mirror_parquet:
            self._write_parquet(snapshot)

        log.info(
            "stored snapshot id=%d %s %s %d contracts",
            snapshot_id,
            snapshot.underlying,
            snapshot.source,
            len(snapshot.contracts),
        )
        return snapshot_id

    def _write_parquet(self, snapshot: ChainSnapshot) -> Optional[Path]:
        """Mirror the chain to Parquet. Silently skipped if pyarrow is absent."""
        if self.parquet_dir is None:
            return None
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            log.debug("pyarrow not installed; skipping parquet mirror")
            return None

        stamp = snapshot.as_of.astimezone(UTC)
        target = self.parquet_dir / snapshot.underlying / stamp.date().isoformat()
        target.mkdir(parents=True, exist_ok=True)
        out = target / f"{snapshot.source}_{stamp.strftime('%H%M%S')}.parquet"
        frame = snapshot.contracts.copy()
        frame["expiry"] = frame["expiry"].map(lambda d: d.isoformat() if d else None)
        frame["underlying"] = snapshot.underlying
        frame["spot"] = snapshot.spot
        frame["as_of"] = stamp.isoformat()
        frame["source"] = snapshot.source
        try:
            frame.to_parquet(out, index=False)
        except (OSError, ValueError) as exc:  # pragma: no cover
            log.warning("parquet mirror failed: %s", exc)
            return None
        return out

    def save_metrics(self, snapshot_id: int, metrics: Dict[str, Any]) -> None:
        """Upsert computed metrics for a snapshot. Numbers and strings both accepted."""
        rows: List[Tuple[int, str, Optional[float], Optional[str]]] = []
        for name, value in metrics.items():
            if value is None:
                continue
            if isinstance(value, (bool, int, float)):
                rows.append((snapshot_id, name, float(value), None))
            else:
                rows.append((snapshot_id, name, None, str(value)))
        if not rows:
            return
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO metrics (snapshot_id, name, value, text_value)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (snapshot_id, name) DO UPDATE SET
                    value=excluded.value, text_value=excluded.text_value
                """,
                rows,
            )

    def record_alert(
        self,
        *,
        underlying: str,
        rule: str,
        severity: str,
        message: str,
        payload: Optional[Dict[str, Any]] = None,
        snapshot_id: Optional[int] = None,
        fired_at: Optional[dt.datetime] = None,
    ) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO alerts
                    (snapshot_id, underlying, rule, severity, message, payload, fired_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    underlying,
                    rule,
                    severity,
                    message,
                    json.dumps(payload or {}, default=str),
                    (fired_at or dt.datetime.now(tz=UTC)).isoformat(),
                ),
            )
            return int(cursor.lastrowid or 0)

    def last_alert_time(self, underlying: str, rule: str) -> Optional[dt.datetime]:
        """When this rule last fired for this underlying — used for cooldown suppression."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT MAX(fired_at) AS t FROM alerts WHERE underlying=? AND rule=?",
                (underlying, rule),
            ).fetchone()
        if row is None or row["t"] is None:
            return None
        return dt.datetime.fromisoformat(row["t"])

    # ------------------------------------------------------------------ reading
    def load_snapshot(self, snapshot_id: int) -> ChainSnapshot:
        """Rehydrate a stored snapshot into a live :class:`ChainSnapshot`."""
        with self.connect() as conn:
            head = conn.execute("SELECT * FROM snapshots WHERE id=?", (snapshot_id,)).fetchone()
            if head is None:
                raise StoreError(f"snapshot {snapshot_id} not found in {self.path}")
            frame = pd.read_sql_query(
                "SELECT contract_symbol, expiry, strike, opt_type, open_interest, volume, "
                "iv, bid, ask, last, vendor_delta, vendor_gamma "
                "FROM contracts WHERE snapshot_id=?",
                conn,
                params=(snapshot_id,),
            )
        return ChainSnapshot(
            underlying=str(head["underlying"]),
            spot=float(head["spot"]),
            as_of=dt.datetime.fromisoformat(str(head["as_of"])),
            source=str(head["source"]),
            contracts=validate_contracts(frame, strict=False),
            meta={**json.loads(head["meta_json"] or "{}"), "snapshot_id": snapshot_id},
        )

    def latest_snapshot_id(
        self,
        underlying: str,
        *,
        source: Optional[str] = None,
        before: Optional[dt.datetime] = None,
        on_date: Optional[dt.date] = None,
    ) -> Optional[int]:
        """Id of the most recent matching snapshot, or ``None``."""
        sql = ["SELECT id FROM snapshots WHERE underlying=?"]
        params: List[Any] = [underlying.upper()]
        if source:
            sql.append("AND source=?")
            params.append(source)
        if before is not None:
            sql.append("AND as_of < ?")
            params.append(before.astimezone(UTC).isoformat())
        if on_date is not None:
            sql.append("AND trade_date=?")
            params.append(on_date.isoformat())
        sql.append("ORDER BY as_of DESC LIMIT 1")
        with self.connect() as conn:
            row = conn.execute(" ".join(sql), params).fetchone()
        return int(row["id"]) if row else None

    def list_snapshots(
        self,
        underlying: Optional[str] = None,
        *,
        limit: int = 50,
        source: Optional[str] = None,
    ) -> pd.DataFrame:
        """Recent snapshots as a frame, newest first."""
        sql = [
            "SELECT id, underlying, source, as_of, trade_date, spot, n_contracts, total_oi "
            "FROM snapshots WHERE 1=1"
        ]
        params: List[Any] = []
        if underlying:
            sql.append("AND underlying=?")
            params.append(underlying.upper())
        if source:
            sql.append("AND source=?")
            params.append(source)
        sql.append("ORDER BY as_of DESC LIMIT ?")
        params.append(int(limit))
        with self.connect() as conn:
            return pd.read_sql_query(" ".join(sql), conn, params=params)

    def metric_history(
        self,
        underlying: str,
        names: Sequence[str],
        *,
        limit: int = 500,
        source: Optional[str] = None,
    ) -> pd.DataFrame:
        """Time series of named metrics, one column per metric, indexed by ``as_of``.

        This is what makes trend questions answerable: *is net vanna building or bleeding
        off?* is a query against this frame, not a fresh fetch.
        """
        if not names:
            return pd.DataFrame()
        placeholders = ",".join("?" for _ in names)
        sql = f"""
            SELECT s.as_of AS as_of, s.spot AS snapshot_spot, m.name AS name,
                   m.value AS value, m.text_value AS text_value
            FROM metrics m
            JOIN snapshots s ON s.id = m.snapshot_id
            WHERE s.underlying = ? AND m.name IN ({placeholders})
            {"AND s.source = ?" if source else ""}
            ORDER BY s.as_of DESC
            LIMIT ?
        """
        params: List[Any] = [underlying.upper(), *names]
        if source:
            params.append(source)
        params.append(int(limit) * max(len(names), 1))
        with self.connect() as conn:
            long = pd.read_sql_query(sql, conn, params=params)
        if long.empty:
            return long

        long["value"] = long["value"].fillna(long["text_value"])
        # Pivot on as_of ALONE. The snapshot's own spot is carried separately and only merged
        # back in if "spot" was not itself one of the requested metrics — including it in the
        # pivot index collides with the "spot" metric column and raises
        # "cannot insert spot, already exists".
        wide = long.pivot_table(index="as_of", columns="name", values="value", aggfunc="last")
        wide = wide.reset_index()
        if "spot" not in wide.columns:
            spots = long.groupby("as_of", as_index=False)["snapshot_spot"].last()
            wide = wide.merge(spots, on="as_of", how="left").rename(
                columns={"snapshot_spot": "spot"}
            )
        wide.columns.name = None
        return wide.sort_values("as_of").reset_index(drop=True)

    def open_interest_change(
        self,
        underlying: str,
        *,
        source: Optional[str] = None,
    ) -> pd.DataFrame:
        """Day-over-day open-interest change by (expiry, strike, type).

        Compares the latest snapshot against the most recent snapshot from an **earlier
        trade date**, restricted to the same ``source``. Cross-source comparison is refused
        (see the provider module for why) — with ``source=None`` the latest snapshot's own
        source is used automatically.

        Returns an empty frame when there is no earlier session to compare against, which is
        the normal state on your first day of collection.
        """
        latest_id = self.latest_snapshot_id(underlying, source=source)
        if latest_id is None:
            return pd.DataFrame()
        latest = self.load_snapshot(latest_id)
        resolved_source = source or latest.source

        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT id FROM snapshots
                WHERE underlying=? AND source=? AND trade_date < ?
                ORDER BY as_of DESC LIMIT 1
                """,
                (underlying.upper(), resolved_source, latest.trade_date().isoformat()),
            ).fetchone()
        if row is None:
            log.info("no earlier session stored for %s (%s)", underlying, resolved_source)
            return pd.DataFrame()

        prior = self.load_snapshot(int(row["id"]))
        keys = ["expiry", "strike", "opt_type"]
        merged = latest.contracts[[*keys, "open_interest"]].merge(
            prior.contracts[[*keys, "open_interest"]],
            on=keys,
            how="outer",
            suffixes=("_now", "_prior"),
        )
        merged[["open_interest_now", "open_interest_prior"]] = merged[
            ["open_interest_now", "open_interest_prior"]
        ].fillna(0.0)
        merged["oi_change"] = merged["open_interest_now"] - merged["open_interest_prior"]
        merged["prior_trade_date"] = prior.trade_date()
        merged["trade_date"] = latest.trade_date()
        return merged.sort_values("oi_change", key=abs, ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------ maintenance
    def prune(self, retain_days: int) -> int:
        """Delete snapshots older than ``retain_days``. Returns rows removed."""
        cutoff = (dt.datetime.now(tz=UTC) - dt.timedelta(days=retain_days)).isoformat()
        with self.connect() as conn:
            ids = [
                int(r["id"])
                for r in conn.execute("SELECT id FROM snapshots WHERE as_of < ?", (cutoff,))
            ]
            if ids:
                marks = ",".join("?" for _ in ids)
                conn.execute(f"DELETE FROM contracts WHERE snapshot_id IN ({marks})", ids)
                conn.execute(f"DELETE FROM metrics WHERE snapshot_id IN ({marks})", ids)
                conn.execute(f"DELETE FROM snapshots WHERE id IN ({marks})", ids)
        if ids:
            with closing(sqlite3.connect(str(self.path))) as conn:
                conn.execute("VACUUM")
        log.info("pruned %d snapshots older than %d days", len(ids), retain_days)
        return len(ids)

    def stats(self) -> Dict[str, Any]:
        """Store-level counts, for ``dealerflow store-info``."""
        with self.connect() as conn:
            snaps = conn.execute(
                "SELECT COUNT(*) n, MIN(as_of) lo, MAX(as_of) hi FROM snapshots"
            ).fetchone()
            contracts = conn.execute("SELECT COUNT(*) n FROM contracts").fetchone()
            alerts = conn.execute("SELECT COUNT(*) n FROM alerts").fetchone()
            per_symbol = conn.execute(
                "SELECT underlying, source, COUNT(*) n FROM snapshots "
                "GROUP BY underlying, source ORDER BY n DESC"
            ).fetchall()
        return {
            "path": str(self.path),
            "size_mb": round(self.path.stat().st_size / 1e6, 2) if self.path.exists() else 0.0,
            "snapshots": int(snaps["n"]),
            "earliest": snaps["lo"],
            "latest": snaps["hi"],
            "contract_rows": int(contracts["n"]),
            "alerts": int(alerts["n"]),
            "by_symbol": [
                {"underlying": r["underlying"], "source": r["source"], "snapshots": int(r["n"])}
                for r in per_symbol
            ],
        }


def _iso(value: Any) -> Optional[str]:
    """Serialise a date-like cell to ISO-8601, or ``None``.

    Row values coming out of ``DataFrame.itertuples`` are typed as a broad union, so the
    ``isoformat`` call needs an explicit narrowing rather than a bare attribute access.
    """
    if value is None:
        return None
    isoformat = getattr(value, "isoformat", None)
    return isoformat() if callable(isoformat) else str(value)


def _f(value: Any) -> Optional[float]:
    """Coerce to float, mapping NaN/None to SQL NULL."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if out != out else out  # NaN check without importing math
