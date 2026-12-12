"""Stage 5: research-period comparison of linear factor-combination models.

Reuses the frozen snapshots, PIT universe and panel from 02_research.py, runs the same
walk-forward splitter for ridge and the RankIC / ICIR / Sharpe / equal combination models,
then scores OOS signals and backtests each with funding, impact and delisting costs.
The sealed holdout is not read.
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import time
from pathlib import Path

import e2e_lib as lib
import numpy as np
import pandas as pd
from vnpy_nt.holdout import assert_before_holdout, load_lock
from vnpy_nt.research import LinearAlphaPipeline, WalkForwardSplitter
from vnpy_nt.snapshot import read_snapshot
from vnpy_nt.trials import TRIAL_FIELDS

ROOT = lib.ROOT
RESULTS = ROOT / "results"
HYPOTHESES = {"alpha": ROOT / "hypotheses" / "XS-001.md", "cta": ROOT / "hypotheses" / "CTA-001.md"}
TRIALS = Path(os.environ["VNPY_NT_TRIALS_LOG"])
SCREEN = {"corr_threshold": lib.LINEAR["corr_threshold"], "ic_min": lib.LINEAR["ic_min"]}
CONFIGS = {
    "ridge": {"model": "ridge", "alpha": lib.LINEAR["alpha"]},
    "equal": {"model": "equal"},
    "rank_ic": {"model": "rank_ic"},
    "icir": {"model": "icir"},
    "sharpe": {"model": "sharpe"},
    "rank_ic_w90": {"model": "rank_ic", "weight_window": 90},
    "icir_w90": {"model": "icir", "weight_window": 90},
    "sharpe_w90": {"model": "sharpe", "weight_window": 90},
}

_STATE: tuple | None = None


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def research(name: str, boundary: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    frame, manifest = read_snapshot(ROOT / "snapshots" / name)
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True).dt.as_unit("ns")
    return frame.loc[frame["ts"] <= boundary].copy(), manifest.sha256


def _init_worker(state_path: str) -> None:
    global _STATE
    with open(state_path, "rb") as stream:
        _STATE = pickle.load(stream)


def _merge_trials(paths: list[Path], target: Path) -> None:
    rows = []
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"per-config trial log is missing or empty: {path}")
        with path.open("r", newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != TRIAL_FIELDS:
                raise ValueError(f"unexpected trial columns in {path}")
            config_rows = list(reader)
        if not config_rows:
            raise ValueError(f"per-config trial log is missing or empty: {path}")
        rows.extend(config_rows)

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a+", newline="", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            stream.seek(0)
            existing_rows = list(csv.reader(stream))
            writer = csv.DictWriter(stream, fieldnames=TRIAL_FIELDS)
            if existing_rows:
                if existing_rows[0] != TRIAL_FIELDS:
                    raise ValueError(f"unexpected trial columns in {target}")
                cumulative = max(len(existing_rows) - 1, 0) + 1
            else:
                writer.writeheader()
                cumulative = 1
            stream.seek(0, os.SEEK_END)
            for row in rows:
                row["n_cumulative"] = cumulative
                writer.writerow(row)
                cumulative += 1
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def run_config(name: str, per_config_trials: bool = False) -> dict:
    trials_path = TRIALS
    if per_config_trials:
        trials_path = ROOT / "work" / f"trials_combine_{name}.csv"
        trials_path.parent.mkdir(parents=True, exist_ok=True)
        trials_path.unlink(missing_ok=True)
        os.environ["VNPY_NT_TRIALS_LOG"] = str(trials_path)
    config = CONFIGS[name]
    d1, h1, funding, panel, features, frame, data_hash, holdout_start = _STATE
    started = time.time()
    pipeline = LinearAlphaPipeline(WalkForwardSplitter(**lib.SPLIT), **config, **SCREEN)
    result = pipeline.run(frame, features, trials_log=trials_path)
    oos = lib.member_signals(result.signals, panel)
    scored = lib.score(oos, panel)
    start_ts = pd.Timestamp(oos["datetime"].min()).tz_localize("UTC")
    run = lib.alpha_backtest(
        d1,
        h1,
        funding,
        oos,
        start_ts,
        holdout_start,
        lab_dir=ROOT / "work" / f"lab_combine_{name}",
        hypothesis=HYPOTHESES["alpha"],
        data_hash=data_hash,
    )
    h1_summary = scored["h1"]["summary"]["rank_ic"]
    h3_summary = scored["h3"]["summary"]["rank_ic"]
    row = {
        "config": name,
        **config,
        "folds": len(result.folds),
        "mean_selected": float(
            sum(len(fold.selected_features) for fold in result.folds) / len(result.folds)
        ),
        "oos_start": str(oos["datetime"].min()),
        "oos_end": str(oos["datetime"].max()),
        "rank_ic_h1": h1_summary["mean"],
        "icir_h1": h1_summary["icir"],
        "rank_ic_h3": h3_summary["mean"],
        "icir_h3": h3_summary["icir"],
        "long_short_h1": scored["h1"]["long_short_mean"],
        "top_turnover_h1": scored["h1"]["top_turnover_mean"],
        "gross": run["metrics"]["gross"],
        "after_all_costs": run["metrics"]["after_all_costs"],
        "cost_1x": run["metrics"]["cost_sensitivity"][0],
        "cost_2x": run["metrics"]["cost_sensitivity"][1],
        "funding": run["metrics"]["funding"],
        "impact": run["metrics"]["impact"],
        "commission": run["metrics"]["commission"],
        "delist": run["metrics"]["delist"],
        "annual_turnover_x": run["metrics"]["annual_turnover_x"],
        "seconds": round(time.time() - started, 1),
    }
    if name != "ridge":
        weights = pd.DataFrame(
            [
                {
                    "fold": index,
                    **{k: v for k, v in fold.coefficients.items() if k != "intercept"},
                }
                for index, fold in enumerate(result.folds)
            ]
        )
        weights.to_csv(RESULTS / f"combine_weights_{name}.csv", index=False)
    log(json.dumps({key: row[key] for key in ("config", "rank_ic_h1", "icir_h1", "seconds")}))
    log(f"{name}: after_all_costs={run['metrics']['after_all_costs']}")
    return row


def main() -> None:
    global _STATE

    lock = json.loads((ROOT / "holdout" / "e2e_demo_1d.lock.json").read_text())
    holdout_start = pd.Timestamp(lock["holdout_start"])
    d1, d1_hash = research("bars_1d", holdout_start)
    h1, h1_hash = research("bars_1h", holdout_start)
    funding, funding_hash = research("funding", holdout_start)
    data_hash = hashlib.sha256(f"{d1_hash}:{h1_hash}:{funding_hash}".encode()).hexdigest()
    summary = json.loads((RESULTS / "research_summary.json").read_text())
    if data_hash != summary["data_hash"]:
        raise RuntimeError("data_hash differs from 02_research")
    assert_before_holdout(
        d1, load_lock(ROOT / "holdout", "e2e_demo_1d"), time_col="ts", interval="1d"
    )
    d1 = lib.mark_dead_bars(d1)
    membership, _ = lib.universe(d1)
    panel, features = lib.build_panel(d1, membership)
    frame = panel[["datetime", "vt_symbol", *features, "label"]].copy()
    frame.loc[~panel["member"].to_numpy(), [*features, "label"]] = np.nan
    log(f"panel rows={len(panel)} features={len(features)}")

    jobs = int(os.environ.get("E2E_COMBINE_JOBS", "1"))
    if jobs < 1:
        raise ValueError("E2E_COMBINE_JOBS must be at least 1")
    jobs = min(len(CONFIGS), jobs)
    if jobs == 1:
        _STATE = (d1, h1, funding, panel, features, frame, data_hash, holdout_start)
        rows = [run_config(name) for name in CONFIGS]
    else:
        state_path = ROOT / "work" / "combine_state.pkl"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with state_path.open("wb") as stream:
            pickle.dump(
                (d1, h1, funding, panel, features, frame, data_hash, holdout_start),
                stream,
            )
        # spawn, not fork: the parent already started polars/vnpy thread pools.
        context = mp.get_context("spawn")
        with context.Pool(
            jobs,
            initializer=_init_worker,
            initargs=(str(state_path),),
        ) as pool:
            rows = pool.starmap(
                run_config,
                [(name, True) for name in CONFIGS],
                chunksize=1,
            )
        _merge_trials(
            [ROOT / "work" / f"trials_combine_{name}.csv" for name in CONFIGS],
            TRIALS,
        )
    (RESULTS / "combine_compare.json").write_text(
        json.dumps(
            {"data_hash": data_hash, "rows": rows}, indent=2, ensure_ascii=False, default=str
        )
    )
    flat = pd.json_normalize(rows)
    flat.to_csv(RESULTS / "combine_compare.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
