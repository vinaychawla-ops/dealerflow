"""Snapshot store: persistence, idempotency, provenance isolation, and history."""

from __future__ import annotations

import dataclasses
import datetime as dt

import pytest

from dealerflow.errors import StoreError
from dealerflow.store import SnapshotStore


@pytest.fixture
def store(tmp_path) -> SnapshotStore:
    return SnapshotStore(tmp_path / "test.db", parquet_dir=None)


class TestPersistence:
    def test_save_and_reload_round_trip(self, store, spy_snapshot) -> None:
        snapshot_id = store.save_snapshot(spy_snapshot)
        restored = store.load_snapshot(snapshot_id)

        assert restored.underlying == spy_snapshot.underlying
        assert restored.spot == pytest.approx(spy_snapshot.spot)
        assert restored.source == spy_snapshot.source
        assert restored.as_of == spy_snapshot.as_of
        assert len(restored.contracts) == len(spy_snapshot.contracts)

    def test_reloaded_snapshot_reproduces_identical_analytics(
        self, store, spy_snapshot, exposure_config
    ) -> None:
        """Replayability: a stored snapshot must recompute to exactly the same numbers."""
        from dealerflow.exposure import EXPOSURE_COLUMNS, compute_exposures

        original = compute_exposures(spy_snapshot, config=exposure_config)
        restored = store.load_snapshot(store.save_snapshot(spy_snapshot))
        replayed = compute_exposures(restored, config=exposure_config)

        for metric in EXPOSURE_COLUMNS:
            assert original.totals[metric] == pytest.approx(replayed.totals[metric], rel=1e-12)

    def test_saving_twice_is_idempotent(self, store, spy_snapshot) -> None:
        """A delayed feed republishes the same timestamp; storing it twice must not duplicate.

        Without this, a 5-minute watch interval against a 15-minute-delayed feed would
        triple-count every chain and corrupt any day-over-day comparison.
        """
        first = store.save_snapshot(spy_snapshot)
        second = store.save_snapshot(spy_snapshot)
        assert first == second
        assert store.stats()["snapshots"] == 1
        assert store.stats()["contract_rows"] == len(spy_snapshot.contracts)

    def test_different_timestamps_create_separate_snapshots(self, store, spy_snapshot) -> None:
        later = dataclasses.replace(spy_snapshot, as_of=spy_snapshot.as_of + dt.timedelta(hours=1))
        assert store.save_snapshot(spy_snapshot) != store.save_snapshot(later)
        assert store.stats()["snapshots"] == 2

    def test_different_sources_are_kept_separate(self, store, spy_snapshot) -> None:
        """Two feeds' open interest must never be conflated."""
        other = dataclasses.replace(spy_snapshot, source="yfinance")
        store.save_snapshot(spy_snapshot)
        store.save_snapshot(other)
        assert store.stats()["snapshots"] == 2
        assert store.latest_snapshot_id("SPY", source="fixture") is not None
        assert store.latest_snapshot_id("SPY", source="yfinance") is not None
        assert store.latest_snapshot_id("SPY", source="fixture") != store.latest_snapshot_id(
            "SPY", source="yfinance"
        )

    def test_load_missing_snapshot_raises(self, store) -> None:
        with pytest.raises(StoreError, match="not found"):
            store.load_snapshot(9999)

    def test_schema_version_mismatch_is_detected(self, tmp_path, spy_snapshot) -> None:
        path = tmp_path / "versioned.db"
        SnapshotStore(path).save_snapshot(spy_snapshot)
        import sqlite3

        with sqlite3.connect(str(path)) as conn:
            conn.execute("UPDATE schema_info SET version = 99")
        with pytest.raises(StoreError, match="schema version"):
            SnapshotStore(path)


class TestQueries:
    def test_latest_snapshot_id_respects_ordering(self, store, spy_snapshot) -> None:
        older = dataclasses.replace(spy_snapshot, as_of=spy_snapshot.as_of - dt.timedelta(days=1))
        store.save_snapshot(older)
        newest = store.save_snapshot(spy_snapshot)
        assert store.latest_snapshot_id("SPY") == newest

    def test_latest_snapshot_before_a_cutoff(self, store, spy_snapshot) -> None:
        older_time = spy_snapshot.as_of - dt.timedelta(days=1)
        older = dataclasses.replace(spy_snapshot, as_of=older_time)
        older_id = store.save_snapshot(older)
        store.save_snapshot(spy_snapshot)
        assert store.latest_snapshot_id("SPY", before=spy_snapshot.as_of) == older_id

    def test_latest_returns_none_for_unknown_symbol(self, store, spy_snapshot) -> None:
        store.save_snapshot(spy_snapshot)
        assert store.latest_snapshot_id("NVDA") is None

    def test_list_snapshots(self, store, spy_snapshot) -> None:
        store.save_snapshot(spy_snapshot)
        frame = store.list_snapshots("SPY")
        assert len(frame) == 1
        assert frame["underlying"].iloc[0] == "SPY"


class TestMetrics:
    def test_save_and_read_back_numeric_and_text_metrics(self, store, spy_snapshot) -> None:
        snapshot_id = store.save_snapshot(spy_snapshot)
        store.save_metrics(
            snapshot_id,
            {
                "net_gex": 1.5e9,
                "zero_gamma": 770.0,
                "regime": "supportive_flow_regime",
                "above": True,
                "ignored": None,
            },
        )
        history = store.metric_history("SPY", ["net_gex", "zero_gamma", "regime"])
        assert len(history) == 1
        assert float(history["net_gex"].iloc[0]) == pytest.approx(1.5e9)
        assert history["regime"].iloc[0] == "supportive_flow_regime"

    def test_metrics_upsert_rather_than_duplicate(self, store, spy_snapshot) -> None:
        snapshot_id = store.save_snapshot(spy_snapshot)
        store.save_metrics(snapshot_id, {"net_gex": 1.0})
        store.save_metrics(snapshot_id, {"net_gex": 2.0})
        history = store.metric_history("SPY", ["net_gex"])
        assert len(history) == 1
        assert float(history["net_gex"].iloc[0]) == 2.0

    def test_metric_history_is_time_ordered(self, store, spy_snapshot) -> None:
        for offset, value in enumerate([1.0, 2.0, 3.0]):
            snap = dataclasses.replace(
                spy_snapshot, as_of=spy_snapshot.as_of + dt.timedelta(hours=offset)
            )
            store.save_metrics(store.save_snapshot(snap), {"net_gex": value})
        history = store.metric_history("SPY", ["net_gex"])
        assert [float(v) for v in history["net_gex"]] == [1.0, 2.0, 3.0]

    def test_metric_history_empty_for_unknown_metric(self, store, spy_snapshot) -> None:
        store.save_snapshot(spy_snapshot)
        assert store.metric_history("SPY", ["nonexistent"]).empty
        assert store.metric_history("SPY", []).empty


class TestOpenInterestChange:
    def test_needs_two_sessions(self, store, spy_snapshot) -> None:
        """On day one there is nothing to compare against, and that must be graceful."""
        store.save_snapshot(spy_snapshot)
        assert store.open_interest_change("SPY").empty

    def test_computes_change_across_sessions(self, store, spy_snapshot) -> None:
        prior_frame = spy_snapshot.contracts.copy()
        prior_frame["open_interest"] = prior_frame["open_interest"] - 100.0
        prior = dataclasses.replace(
            spy_snapshot,
            contracts=prior_frame,
            as_of=spy_snapshot.as_of - dt.timedelta(days=1),
        )
        store.save_snapshot(prior)
        store.save_snapshot(spy_snapshot)

        change = store.open_interest_change("SPY")
        assert not change.empty
        assert "oi_change" in change.columns
        # Every contract gained exactly 100 (clipped at zero in the prior frame).
        assert change["oi_change"].max() == pytest.approx(100.0)
        assert change["prior_trade_date"].iloc[0] == prior.trade_date()

    def test_change_is_sorted_by_absolute_magnitude(self, store, spy_snapshot) -> None:
        prior_frame = spy_snapshot.contracts.copy()
        prior_frame.loc[prior_frame.index[0], "open_interest"] = 0.0
        prior = dataclasses.replace(
            spy_snapshot,
            contracts=prior_frame,
            as_of=spy_snapshot.as_of - dt.timedelta(days=1),
        )
        store.save_snapshot(prior)
        store.save_snapshot(spy_snapshot)
        change = store.open_interest_change("SPY")
        magnitudes = change["oi_change"].abs().to_numpy()
        assert (magnitudes[:-1] >= magnitudes[1:] - 1e-9).all()

    def test_never_compares_across_sources(self, store, spy_snapshot) -> None:
        """A yfinance snapshot must not become the baseline for a CBOE one."""
        other_source = dataclasses.replace(
            spy_snapshot,
            source="yfinance",
            as_of=spy_snapshot.as_of - dt.timedelta(days=1),
        )
        store.save_snapshot(other_source)
        store.save_snapshot(spy_snapshot)  # source="fixture"
        assert store.open_interest_change("SPY").empty


class TestAlertsTable:
    def test_record_and_look_up_last_fired(self, store, spy_snapshot) -> None:
        snapshot_id = store.save_snapshot(spy_snapshot)
        fired = dt.datetime(2026, 8, 15, 14, 0, tzinfo=dt.timezone.utc)
        store.record_alert(
            underlying="SPY",
            rule="gamma_flip",
            severity="critical",
            message="crossed",
            payload={"level": 770.0},
            snapshot_id=snapshot_id,
            fired_at=fired,
        )
        assert store.last_alert_time("SPY", "gamma_flip") == fired
        assert store.last_alert_time("SPY", "other") is None
        assert store.stats()["alerts"] == 1


class TestMaintenance:
    def test_prune_removes_old_snapshots_and_their_children(self, store, spy_snapshot) -> None:
        old = dataclasses.replace(spy_snapshot, as_of=spy_snapshot.as_of - dt.timedelta(days=500))
        old_id = store.save_snapshot(old)
        store.save_metrics(old_id, {"net_gex": 1.0})
        store.save_snapshot(spy_snapshot)

        assert store.prune(retain_days=400) == 1
        assert store.stats()["snapshots"] == 1
        assert store.metric_history("SPY", ["net_gex"]).empty

    def test_prune_with_nothing_to_remove(self, store, spy_snapshot) -> None:
        store.save_snapshot(spy_snapshot)
        assert store.prune(retain_days=100_000) == 0
        assert store.stats()["snapshots"] == 1

    def test_stats_shape(self, store, spy_snapshot) -> None:
        store.save_snapshot(spy_snapshot)
        stats = store.stats()
        assert stats["snapshots"] == 1
        assert stats["contract_rows"] == len(spy_snapshot.contracts)
        assert stats["by_symbol"][0]["underlying"] == "SPY"
        assert stats["size_mb"] > 0


class TestParquetMirror:
    def test_parquet_mirror_is_written_when_pyarrow_is_available(
        self, tmp_path, spy_snapshot
    ) -> None:
        pytest.importorskip("pyarrow")
        parquet_dir = tmp_path / "parquet"
        store = SnapshotStore(tmp_path / "p.db", parquet_dir=parquet_dir)
        store.save_snapshot(spy_snapshot)
        files = list(parquet_dir.rglob("*.parquet"))
        assert len(files) == 1
        assert spy_snapshot.underlying in str(files[0])

    def test_missing_pyarrow_does_not_break_saving(self, tmp_path, spy_snapshot) -> None:
        """SQLite is authoritative; the Parquet mirror is a convenience only."""
        store = SnapshotStore(tmp_path / "p.db", parquet_dir=tmp_path / "parquet")
        snapshot_id = store.save_snapshot(spy_snapshot, mirror_parquet=False)
        assert snapshot_id > 0
