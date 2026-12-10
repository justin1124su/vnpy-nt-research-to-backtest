"""Immutable, content-verified snapshots of cleaned bar data."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vnpy_nt.clean import CleanReport


@dataclass(frozen=True)
class SnapshotManifest:
    name: str
    sha256: str
    rows: int
    symbols: list[str]
    start: str | None
    end: str | None
    interval: str
    source: str | None
    created_at: str
    params: dict
    report: dict | None


def _json_value(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, np.datetime64):
        return None if np.isnat(value) else pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(item) for item in value]
    return value


def _report_dict(report: CleanReport | None) -> dict | None:
    if report is None:
        return None
    per_symbol = report.per_symbol.reset_index().to_dict(orient="records")
    return _json_value(
        {
            "source": report.source,
            "rows_in": report.rows_in,
            "rows_out": report.rows_out,
            "quote_volume_estimated": report.quote_volume_estimated,
            "per_symbol": per_symbol,
        }
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_snapshot(
    df: pd.DataFrame,
    root: str | Path,
    name: str,
    *,
    interval: str,
    source: str | None = None,
    params: dict | None = None,
    report: CleanReport | None = None,
) -> Path:
    """Write a cleaned dataset once, then lock its files and directory read-only."""
    if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("name must be a single non-empty path component")
    missing = {"symbol", "ts"}.difference(df.columns)
    if missing:
        raise ValueError(f"snapshot data is missing columns: {', '.join(sorted(missing))}")
    if not interval:
        raise ValueError("interval must not be empty")

    timestamps = pd.to_datetime(df["ts"], utc=True, errors="raise")
    valid_timestamps = timestamps.dropna()
    start = valid_timestamps.min().isoformat() if not valid_timestamps.empty else None
    end = valid_timestamps.max().isoformat() if not valid_timestamps.empty else None
    symbols = sorted(df["symbol"].dropna().astype(str).unique().tolist())
    actual_source = source if source is not None else df.attrs.get("source")
    manifest_values = {
        "name": name,
        "rows": len(df),
        "symbols": symbols,
        "start": start,
        "end": end,
        "interval": interval,
        "source": actual_source,
        "created_at": datetime.now(UTC).isoformat(),
        "params": _json_value(params or {}),
        "report": _report_dict(report),
    }

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    snapshot_path = root_path / name
    snapshot_path.mkdir(exist_ok=False)
    data_path = snapshot_path / "data.parquet"
    manifest_path = snapshot_path / "manifest.json"
    try:
        df.to_parquet(data_path, index=False)
        manifest = SnapshotManifest(
            sha256=_sha256(data_path),
            **manifest_values,
        )
        manifest_path.write_text(
            json.dumps(_json_value(manifest.__dict__), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        current_umask = os.umask(0)
        os.umask(current_umask)
        file_mode = 0o444 & ~current_umask
        directory_mode = 0o555 & ~current_umask
        data_path.chmod(file_mode)
        manifest_path.chmod(file_mode)
        snapshot_path.chmod(directory_mode)
    except Exception:
        for child in snapshot_path.iterdir():
            child.chmod(0o644)
        snapshot_path.chmod(0o755)
        shutil.rmtree(snapshot_path)
        raise
    return snapshot_path


def read_snapshot(
    path: str | Path,
    verify: bool = True,
) -> tuple[pd.DataFrame, SnapshotManifest]:
    """Read a snapshot and, by default, verify its Parquet digest and row count."""
    snapshot_path = Path(path)
    if snapshot_path.is_file() and snapshot_path.name == "manifest.json":
        manifest_path = snapshot_path
        snapshot_path = snapshot_path.parent
    else:
        manifest_path = snapshot_path / "manifest.json"
    data_path = snapshot_path / "data.parquet"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = SnapshotManifest(**payload)
    if verify and _sha256(data_path) != manifest.sha256:
        raise ValueError("snapshot data hash does not match manifest")
    frame = pd.read_parquet(data_path)
    if verify and len(frame) != manifest.rows:
        raise ValueError("snapshot row count does not match manifest")
    frame.attrs["snapshot_sha256"] = manifest.sha256
    if manifest.source is not None:
        frame.attrs["source"] = manifest.source
    return frame, manifest
