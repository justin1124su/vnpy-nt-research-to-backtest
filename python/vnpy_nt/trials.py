"""Append-only experiment logging."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from inspect import signature
from pathlib import Path
from typing import Any

import pandas as pd

TRIAL_FIELDS = [
    "run_id",
    "timestamp_utc",
    "kind",
    "param_hash",
    "params_json",
    "data_hash",
    "hypothesis_hash",
    "metrics_json",
    "verdict",
    "notes",
    "n_cumulative",
]


def default_trials_log() -> Path | None:
    """Return the configured trial log path, if any."""
    value = os.getenv("VNPY_NT_TRIALS_LOG")
    return Path(value) if value else None


def _configured_path(path: str | Path | None) -> Path | None:
    return Path(path) if path is not None else default_trials_log()


def log_trial(
    path: str | Path,
    *,
    kind: str,
    params: dict,
    metrics: dict,
    data_hash: str | None = None,
    hypothesis_hash: str | None = None,
    verdict: str = "",
    notes: str = "",
    run_id: str | None = None,
) -> dict:
    """Append one trial row under an exclusive file lock."""
    params_json = json.dumps(params, sort_keys=True, default=str)
    param_hash = hashlib.sha256(params_json.encode("utf-8")).hexdigest()[:12]
    row = {
        "run_id": run_id or uuid.uuid4().hex[:12],
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "kind": kind,
        "param_hash": param_hash,
        "params_json": params_json,
        "data_hash": data_hash,
        "hypothesis_hash": hypothesis_hash,
        "metrics_json": json.dumps(metrics, sort_keys=True, default=str),
        "verdict": verdict,
        "notes": notes,
        "n_cumulative": 0,
    }
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a+", newline="", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.seek(0)
            existing_rows = list(csv.reader(stream))
            if existing_rows:
                cumulative = max(len(existing_rows) - 1, 0) + 1
            else:
                csv.DictWriter(stream, fieldnames=TRIAL_FIELDS).writeheader()
                cumulative = 1
            row["n_cumulative"] = cumulative
            stream.seek(0, os.SEEK_END)
            csv.DictWriter(stream, fieldnames=TRIAL_FIELDS).writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    return row


def read_trials(path: str | Path) -> pd.DataFrame:
    """Read the append-only trial log."""
    log_path = Path(path)
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=TRIAL_FIELDS)
    return pd.read_csv(log_path)


def log_trial_if_configured(
    path: str | Path | None,
    *,
    kind: str,
    params: dict,
    metrics: dict,
    data_hash: str | None = None,
    hypothesis_hash: str | None = None,
    verdict: str = "",
    notes: str = "",
) -> dict | None:
    log_path = _configured_path(path)
    if log_path is None:
        return None
    return log_trial(
        log_path,
        kind=kind,
        params=params,
        metrics=metrics,
        data_hash=data_hash,
        hypothesis_hash=hypothesis_hash,
        verdict=verdict,
        notes=notes,
    )


def input_data_hash(*values: Any) -> str | None:
    """Find a content hash in the attrs of an input frame or AlphaDataset."""
    for value in values:
        if value is None:
            continue
        attrs = getattr(value, "attrs", None)
        if isinstance(attrs, Mapping):
            for key in ("snapshot_sha256", "data_hash", "sha256"):
                if attrs.get(key):
                    return str(attrs[key])
        for name in ("raw_df", "result_df"):
            frame = getattr(value, name, None)
            if frame is not None and frame is not value:
                result = input_data_hash(frame)
                if result is not None:
                    return result
    return None


def bind_parameters(method: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict:
    """Bind values accepted by a backtesting engine's set_parameters method."""
    bound = signature(method).bind(*args, **kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


def log_engine_statistics(engine: Any, kind: str, statistics: dict) -> dict | None:
    strategy_class = getattr(
        engine,
        "_trial_strategy_class",
        getattr(engine, "strategy_class", None),
    )
    strategy = getattr(engine, "strategy", None)
    strategy_name = getattr(strategy_class, "__name__", None)
    if strategy_name is None and strategy is not None:
        strategy_name = type(strategy).__name__
    setting = getattr(engine, "_trial_strategy_setting", None)
    if setting is None:
        setting = getattr(engine, "strategy_setting", None)
    if setting is None and strategy is not None:
        setting = getattr(strategy, "setting", {})
    metric_names = (
        "total_return",
        "annual_return",
        "sharpe_ratio",
        "max_ddpercent",
        "total_trade_count",
    )
    metrics = {
        name: statistics[name]
        for name in metric_names
        if name in statistics
    }
    data_hash = getattr(engine, "data_hash", None)
    if data_hash is None:
        data_hash = input_data_hash(getattr(engine, "history_data", None))
    return log_trial_if_configured(
        getattr(engine, "trials_log", None),
        kind=kind,
        params={
            "set_parameters": getattr(engine, "_trial_parameters", {}),
            "strategy_class": strategy_name,
            "setting": setting or {},
        },
        metrics=metrics,
        data_hash=data_hash,
        hypothesis_hash=getattr(engine, "_trial_hypothesis_hash", None),
    )
