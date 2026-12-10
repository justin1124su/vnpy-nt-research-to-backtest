from __future__ import annotations

import json
import os
import stat

import pandas as pd
import pytest
from vnpy_nt.holdout import (
    HoldoutLock,
    assert_before_holdout,
    evaluate_holdout,
    load_lock,
    lock_holdout,
)
from vnpy_nt.snapshot import read_snapshot
from vnpy_nt.trials import read_trials


def _data(days: int = 400) -> pd.DataFrame:
    timestamps = pd.date_range(
        "2023-01-01",
        periods=days,
        freq="D",
        tz="UTC",
    )
    return pd.DataFrame(
        {
            "symbol": ["BTCUSDT"] * days,
            "ts": timestamps,
            "close": range(days),
        }
    )


def _restore_permissions(root, name: str) -> None:
    snapshot = root / name
    if snapshot.exists():
        snapshot.chmod(0o755)
        for child in snapshot.iterdir():
            child.chmod(0o644)
    for suffix in (".lock.json", ".evaluated.json"):
        path = root / f"{name}{suffix}"
        if path.exists():
            path.chmod(0o644)


def test_lock_holdout_splits_final_year_and_is_read_only(tmp_path) -> None:
    research, lock = lock_holdout(_data(), tmp_path, "year", interval="1d")
    try:
        holdout, manifest = read_snapshot(tmp_path / "year")
        assert len(research) == 35
        assert research["ts"].max() == pd.Timestamp(lock.holdout_start)
        assert len(holdout) == 365
        assert holdout["ts"].min() > pd.Timestamp(lock.holdout_start)
        assert lock.holdout_end == "2024-02-04T00:00:00+00:00"
        assert lock.sha256 == manifest.sha256
        assert load_lock(tmp_path, "year") == lock
        assert stat.S_IMODE((tmp_path / "year.lock.json").stat().st_mode) == 0o444

        with pytest.raises(FileExistsError):
            lock_holdout(_data(), tmp_path, "year", interval="1d")
    finally:
        _restore_permissions(tmp_path, "year")


def test_lock_holdout_rejects_empty_research_period(tmp_path) -> None:
    with pytest.raises(ValueError, match="research period is empty"):
        lock_holdout(_data(100), tmp_path, "too-short", days=365, interval="1d")


def test_holdout_files_respect_current_umask(tmp_path) -> None:
    current_umask = os.umask(0o077)
    try:
        lock_holdout(_data(), tmp_path, "private", interval="1d")
    finally:
        os.umask(current_umask)

    try:
        assert stat.S_IMODE((tmp_path / "private.lock.json").stat().st_mode) == 0o400
        assert stat.S_IMODE((tmp_path / "private").stat().st_mode) == 0o500
        assert stat.S_IMODE((tmp_path / "private" / "data.parquet").stat().st_mode) == 0o400
    finally:
        _restore_permissions(tmp_path, "private")


def test_assert_before_holdout_respects_open_and_close_stamps() -> None:
    lock = HoldoutLock(
        name="test",
        root="/unused",
        holdout_start="2024-01-01T00:01:00+00:00",
        holdout_end="2024-01-02T00:00:00+00:00",
        days=1,
        sha256="hash",
        created_at="2024-01-01T00:00:00+00:00",
    )
    assert_before_holdout(
        pd.DataFrame({"ts": [pd.Timestamp("2024-01-01 00:01")]}),
        lock,
    )
    assert_before_holdout(
        pd.DataFrame({"datetime": [pd.Timestamp("2024-01-01 00:00")]}),
        lock,
        time_col="datetime",
        stamp="open",
        interval="1m",
    )
    with pytest.raises(ValueError, match="reaches holdout"):
        assert_before_holdout(
            pd.DataFrame({"ts": [pd.Timestamp("2024-01-01 00:02")]}),
            lock,
        )
    with pytest.raises(ValueError, match="reaches holdout"):
        assert_before_holdout(
            pd.DataFrame({"datetime": [pd.Timestamp("2024-01-01 00:01")]}),
            lock,
            time_col="datetime",
            stamp="open",
            interval="1m",
        )


def test_evaluate_holdout_records_metrics_and_rejects_repeat(
    tmp_path,
    monkeypatch,
) -> None:
    research, _ = lock_holdout(_data(), tmp_path, "evaluate", interval="1d")
    log_path = tmp_path / "trials.csv"
    monkeypatch.setenv("VNPY_NT_TRIALS_LOG", str(log_path))
    try:
        metrics = evaluate_holdout(
            tmp_path,
            "evaluate",
            lambda frame: {"rows": len(frame)},
            context=research.tail(2),
        )
        assert metrics == {"rows": 367}
        evaluated_path = tmp_path / "evaluate.evaluated.json"
        evaluation = json.loads(evaluated_path.read_text(encoding="utf-8"))
        assert evaluation["status"] == "completed"
        assert evaluation["metrics"] == metrics
        assert evaluation["started_at"] < evaluation["finished_at"]
        assert stat.S_IMODE(evaluated_path.stat().st_mode) == 0o444
        trial = read_trials(log_path).iloc[0]
        assert trial["kind"] == "holdout"
        assert trial["data_hash"] == load_lock(tmp_path, "evaluate").sha256

        with pytest.raises(RuntimeError, match="holdout already evaluated"):
            evaluate_holdout(tmp_path, "evaluate", lambda frame: {})
    finally:
        _restore_permissions(tmp_path, "evaluate")


def test_failed_holdout_evaluation_is_consumed(tmp_path) -> None:
    lock_holdout(_data(), tmp_path, "failed", interval="1d")
    try:
        def fail(_frame):
            raise ValueError("no score")

        with pytest.raises(ValueError, match="no score"):
            evaluate_holdout(tmp_path, "failed", fail)

        evaluated_path = tmp_path / "failed.evaluated.json"
        record = json.loads(evaluated_path.read_text(encoding="utf-8"))
        assert record["status"] == "failed"
        assert record["started_at"] < record["finished_at"]
        assert stat.S_IMODE(evaluated_path.stat().st_mode) == 0o444
        with pytest.raises(RuntimeError, match="holdout already evaluated"):
            evaluate_holdout(tmp_path, "failed", lambda frame: {})
    finally:
        _restore_permissions(tmp_path, "failed")


def test_evaluate_holdout_verifies_snapshot_before_consuming(tmp_path) -> None:
    lock_holdout(_data(), tmp_path, "tampered", interval="1d")
    try:
        data_path = tmp_path / "tampered" / "data.parquet"
        data_path.chmod(0o644)
        data_path.write_bytes(data_path.read_bytes() + b"tamper")

        with pytest.raises(ValueError, match="hash"):
            evaluate_holdout(tmp_path, "tampered", lambda frame: {})
        assert not (tmp_path / "tampered.evaluated.json").exists()
    finally:
        _restore_permissions(tmp_path, "tampered")


def test_evaluate_holdout_normalizes_timestamp_metric_keys(tmp_path) -> None:
    lock_holdout(_data(), tmp_path, "timestamp-metrics", interval="1d")
    log_path = tmp_path / "timestamp-trials.csv"
    metric_key = pd.Timestamp("2024-01-01 00:00:00+00:00")
    metric_value = pd.Timestamp("2024-01-02 00:00:00+00:00")
    try:
        metrics = evaluate_holdout(
            tmp_path,
            "timestamp-metrics",
            lambda _frame: {metric_key: {"checked_at": metric_value}},
            trials_log=log_path,
        )

        expected = {str(metric_key): {"checked_at": str(metric_value)}}
        assert metrics == expected
        evaluation = json.loads(
            (tmp_path / "timestamp-metrics.evaluated.json").read_text(
                encoding="utf-8"
            )
        )
        assert evaluation["metrics"] == expected
        trial = read_trials(log_path).iloc[0]
        assert json.loads(trial["metrics_json"]) == expected
    finally:
        _restore_permissions(tmp_path, "timestamp-metrics")


def test_evaluate_holdout_normalization_failure_is_recorded(tmp_path) -> None:
    lock_holdout(_data(), tmp_path, "unserializable-metrics", interval="1d")

    class Unserializable:
        def __str__(self) -> str:
            raise RuntimeError("cannot stringify metric")

    try:
        with pytest.raises(RuntimeError, match="cannot stringify metric"):
            evaluate_holdout(
                tmp_path,
                "unserializable-metrics",
                lambda _frame: {"bad": Unserializable()},
            )
        record = json.loads(
            (tmp_path / "unserializable-metrics.evaluated.json").read_text(
                encoding="utf-8"
            )
        )
        assert record["status"] == "failed"
        assert "cannot stringify metric" in record["error"]
    finally:
        _restore_permissions(tmp_path, "unserializable-metrics")
