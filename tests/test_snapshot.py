from __future__ import annotations

import os
import stat

import pandas as pd
import pytest
from vnpy_nt.clean import CleanReport
from vnpy_nt.snapshot import read_snapshot, write_snapshot


def _snapshot_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "symbol": ["BTCUSDT", "BTCUSDT"],
            "ts": pd.date_range("2024-01-01", periods=2, freq="min", tz="UTC"),
            "close": [10.0, 11.0],
        }
    )
    frame.attrs["source"] = "synthetic"
    return frame


def _snapshot_report() -> CleanReport:
    per_symbol = pd.DataFrame(
        {
            "first_ts": [pd.Timestamp("2024-01-01", tz="UTC")],
            "last_ts": [pd.Timestamp("2024-01-01 00:01", tz="UTC")],
            "gaps_filled": [0],
        },
        index=pd.Index(["BTCUSDT"], name="symbol"),
    )
    return CleanReport(
        source="synthetic",
        rows_in=2,
        rows_out=2,
        per_symbol=per_symbol,
        quote_volume_estimated=False,
    )


def _restore_permissions(path) -> None:
    path.chmod(0o755)
    for child in path.iterdir():
        child.chmod(0o644)


def test_snapshot_round_trip_manifest_report_and_read_only_permissions(tmp_path) -> None:
    original = _snapshot_frame()
    path = write_snapshot(
        original,
        tmp_path,
        "cleaned-bars",
        interval="1m",
        params={"fill": "nan"},
        report=_snapshot_report(),
    )
    try:
        loaded, manifest = read_snapshot(path)

        pd.testing.assert_frame_equal(loaded, original)
        assert loaded.attrs["snapshot_sha256"] == manifest.sha256
        assert manifest.name == "cleaned-bars"
        assert manifest.rows == 2
        assert manifest.symbols == ["BTCUSDT"]
        assert manifest.start == "2024-01-01T00:00:00+00:00"
        assert manifest.end == "2024-01-01T00:01:00+00:00"
        assert manifest.source == "synthetic"
        assert manifest.params == {"fill": "nan"}
        assert manifest.report["per_symbol"][0]["first_ts"] == ("2024-01-01T00:00:00+00:00")
        assert stat.S_IMODE((path / "data.parquet").stat().st_mode) == 0o444
        assert stat.S_IMODE((path / "manifest.json").stat().st_mode) == 0o444
        assert stat.S_IMODE(path.stat().st_mode) == 0o555
    finally:
        _restore_permissions(path)


def test_snapshot_modes_respect_current_umask(tmp_path) -> None:
    current_umask = os.umask(0o077)
    try:
        path = write_snapshot(_snapshot_frame(), tmp_path, "private", interval="1m")
    finally:
        os.umask(current_umask)

    try:
        assert stat.S_IMODE((path / "data.parquet").stat().st_mode) == 0o400
        assert stat.S_IMODE((path / "manifest.json").stat().st_mode) == 0o400
        assert stat.S_IMODE(path.stat().st_mode) == 0o500
    finally:
        _restore_permissions(path)


def test_snapshot_detects_modified_parquet_bytes(tmp_path) -> None:
    path = write_snapshot(_snapshot_frame(), tmp_path, "corrupted", interval="1m")
    try:
        data_path = path / "data.parquet"
        data_path.chmod(0o644)
        data_path.write_bytes(data_path.read_bytes() + b"corrupt")

        with pytest.raises(ValueError, match="hash"):
            read_snapshot(path)
    finally:
        _restore_permissions(path)


def test_snapshot_cannot_be_written_twice(tmp_path) -> None:
    existing = tmp_path / "already-there"
    existing.mkdir()

    with pytest.raises(FileExistsError):
        write_snapshot(_snapshot_frame(), tmp_path, "already-there", interval="1m")
