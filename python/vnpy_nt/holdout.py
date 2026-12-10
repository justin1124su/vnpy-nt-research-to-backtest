"""Immutable holdout locks and one-time evaluation."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd

from vnpy_nt.clean import INTERVALS
from vnpy_nt.snapshot import read_snapshot, write_snapshot
from vnpy_nt.trials import log_trial_if_configured


@dataclass(frozen=True)
class HoldoutLock:
    name: str
    root: str
    holdout_start: str
    holdout_end: str
    days: int
    sha256: str
    created_at: str


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("name must be a single non-empty path component")


def _readonly_mode(mode: int) -> int:
    current_umask = os.umask(0)
    os.umask(current_umask)
    return mode & ~current_umask


def _write_readonly(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    path.chmod(_readonly_mode(0o444))


def _normalize_metrics(metrics: dict) -> dict:
    def stringify_keys(value):
        if isinstance(value, dict):
            return {str(key): stringify_keys(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [stringify_keys(item) for item in value]
        return value

    return json.loads(
        json.dumps(stringify_keys(metrics), sort_keys=True, default=str)
    )


def _lock_path(root: str | Path, name: str) -> Path:
    _validate_name(name)
    return Path(root) / f"{name}.lock.json"


def lock_holdout(
    df: pd.DataFrame,
    root: str | Path,
    name: str,
    *,
    days: int = 365,
    interval: str = "1m",
    time_col: str = "ts",
) -> tuple[pd.DataFrame, HoldoutLock]:
    """Snapshot the final ``days`` and return only research-period rows."""
    _validate_name(name)
    if days <= 0:
        raise ValueError("days must be positive")
    if time_col not in df.columns:
        raise ValueError(f"input is missing time column: {time_col}")
    timestamps = pd.to_datetime(df[time_col], utc=True, errors="raise")
    if timestamps.empty or timestamps.isna().any():
        raise ValueError("holdout data requires non-empty, valid timestamps")

    holdout_end = timestamps.max()
    holdout_start = holdout_end.ceil("1D") - pd.Timedelta(days=days)
    research_mask = timestamps <= holdout_start
    holdout_mask = timestamps > holdout_start
    if not research_mask.any():
        raise ValueError("research period is empty")

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    lock_file = _lock_path(root_path, name)
    if lock_file.exists():
        raise FileExistsError(lock_file)

    holdout_frame = df.loc[holdout_mask].copy()
    if "ts" not in holdout_frame.columns:
        holdout_frame["ts"] = timestamps.loc[holdout_mask].array
    snapshot_path = write_snapshot(
        holdout_frame,
        root_path,
        name,
        interval=interval,
    )
    _, manifest = read_snapshot(snapshot_path)
    lock = HoldoutLock(
        name=name,
        root=str(root_path.resolve()),
        holdout_start=holdout_start.isoformat(),
        holdout_end=holdout_end.isoformat(),
        days=days,
        sha256=manifest.sha256,
        created_at=datetime.now(UTC).isoformat(),
    )
    created_lock = False
    try:
        with lock_file.open("x", encoding="utf-8") as stream:
            created_lock = True
            json.dump(asdict(lock), stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        lock_file.chmod(_readonly_mode(0o444))
    except Exception:
        if created_lock:
            lock_file.unlink(missing_ok=True)
        raise
    return df.loc[research_mask].copy(), lock


def load_lock(root: str | Path, name: str) -> HoldoutLock:
    """Load an existing immutable holdout lock."""
    lock_file = _lock_path(root, name)
    return HoldoutLock(**json.loads(lock_file.read_text(encoding="utf-8")))


def assert_before_holdout(
    df: pd.DataFrame,
    lock: HoldoutLock,
    *,
    time_col: str = "ts",
    stamp: Literal["close", "open"] = "close",
    interval: str = "1m",
) -> None:
    """Reject rows whose close-stamped time reaches into the holdout."""
    if time_col not in df.columns:
        raise ValueError(f"input is missing time column: {time_col}")
    if stamp not in {"close", "open"}:
        raise ValueError("stamp must be 'close' or 'open'")
    times = pd.to_datetime(df[time_col], utc=True, errors="raise")
    if times.isna().any():
        raise ValueError("timestamps must not be missing")
    if stamp == "open":
        if interval not in INTERVALS:
            raise ValueError(f"unsupported interval: {interval}")
        times = times + pd.Timedelta(minutes=INTERVALS[interval][1])
    holdout_start = pd.Timestamp(lock.holdout_start)
    if (times > holdout_start).any():
        latest = times.max()
        raise ValueError(
            f"data reaches holdout: latest close stamp {latest.isoformat()} "
            f"is after {holdout_start.isoformat()}"
        )


def evaluate_holdout(
    root: str | Path,
    name: str,
    fn: Callable[[pd.DataFrame], dict],
    *,
    context: pd.DataFrame | None = None,
    trials_log: str | Path | None = None,
) -> dict:
    """Evaluate once; context is only for feature warmup, never scoring.

    Callers must restrict all scoring to rows after ``holdout_start`` even when
    context rows are concatenated for feature warmup.
    """
    lock = load_lock(root, name)
    root_path = Path(root).resolve()
    if lock.name != name or Path(lock.root).resolve() != root_path:
        raise ValueError("holdout lock identity does not match requested root and name")
    snapshot_path = root_path / name
    holdout, manifest = read_snapshot(snapshot_path, verify=True)
    if manifest.sha256 != lock.sha256:
        raise ValueError("holdout snapshot hash does not match lock")

    evaluation_file = root_path / f"{name}.evaluated.json"
    started_at = datetime.now(UTC).isoformat()
    started_record = {"status": "started", "started_at": started_at}
    try:
        with evaluation_file.open("x", encoding="utf-8") as stream:
            json.dump(started_record, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise RuntimeError("holdout already evaluated") from exc

    frame = pd.concat([context, holdout]) if context is not None else holdout
    try:
        metrics = fn(frame)
        if not isinstance(metrics, dict):
            raise TypeError("holdout evaluation function must return a dict")
        metrics = _normalize_metrics(metrics)
    except Exception as exc:
        _write_readonly(
            evaluation_file,
            {
                "status": "failed",
                "started_at": started_at,
                "finished_at": datetime.now(UTC).isoformat(),
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise

    evaluation = {
        "status": "completed",
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "metrics": metrics,
    }
    _write_readonly(evaluation_file, evaluation)
    log_trial_if_configured(
        trials_log,
        kind="holdout",
        params={
            "name": name,
            "holdout_start": lock.holdout_start,
            "holdout_end": lock.holdout_end,
            "days": lock.days,
        },
        metrics=metrics,
        data_hash=lock.sha256,
    )
    return metrics
