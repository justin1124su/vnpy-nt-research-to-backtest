"""Stage 4: research-period comparison of sleeve weighting methods, with and without RiskOverlay.

Uses only the research period (before the sealed holdout); the holdout is not read.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import e2e_lib as lib
import numpy as np
import pandas as pd
from vnpy_nt import RiskOverlay, compare_weight_methods, log_trial, validate_hypothesis
from vnpy_nt.holdout import assert_before_holdout, load_lock
from vnpy_nt.snapshot import read_snapshot

ROOT = lib.ROOT
RESULTS = ROOT / "results"
HYPOTHESES = {"alpha": ROOT / "hypotheses" / "XS-001.md", "cta": ROOT / "hypotheses" / "CTA-001.md"}
TRIALS = Path(os.environ["VNPY_NT_TRIALS_LOG"])
METHODS = ("equal", "inverse_vol", "risk_parity", "hrp")
RISKS = {"none": None, "vol_target_20": RiskOverlay()}
CAPITAL = 2 * lib.CAPITAL


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def research(name: str, boundary: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    frame, manifest = read_snapshot(ROOT / "snapshots" / name)
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True).dt.as_unit("ns")
    return frame.loc[frame["ts"] <= boundary].copy(), manifest.sha256


def annual_vol(out: pd.DataFrame) -> float:
    previous = out["equity"].shift(1)
    previous.iloc[0] = CAPITAL
    return float((out["net_pnl"] / previous).std() * math.sqrt(365))


def main() -> None:
    for path in HYPOTHESES.values():
        validate_hypothesis(path)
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
    d1 = d1.sort_values(["symbol", "ts"], kind="stable").reset_index(drop=True)
    d1 = lib.mark_dead_bars(d1)
    chosen = summary["chosen_model"]
    signals = pd.read_parquet(RESULTS / f"signals_{chosen}.parquet")
    start_ts = pd.Timestamp(signals["datetime"].min()).tz_localize("UTC")
    log(f"research {start_ts} -> {holdout_start}; model={chosen}")

    alpha_run = lib.alpha_backtest(
        d1,
        h1,
        funding,
        signals,
        start_ts,
        holdout_start,
        lab_dir=ROOT / "work" / "lab_allocation",
        hypothesis=HYPOTHESES["alpha"],
        data_hash=data_hash,
    )
    bars = alpha_run["bars"]
    base = lib.make_allocator(
        alpha_run, signals, funding, start_ts, holdout_start, hypotheses=HYPOTHESES
    )
    reference = base.run(bars, data_hash=data_hash)
    previous = json.loads((RESULTS / "backtest.json").read_text())["portfolio"]
    reference_return = float(reference["equity"].iloc[-1] / CAPITAL - 1)
    log(f"risk_parity reproduce: {reference_return:.6f} vs 02 {previous['total_return']:.6f}")

    rows, reports = [], {}
    for risk_name, risk in RISKS.items():
        allocator = copy.copy(base)
        allocator.risk = risk
        table = compare_weight_methods(allocator, base.sleeve_results, bars)
        for method in METHODS:
            replay = copy.copy(allocator)
            replay.weight_method = method
            out = replay.replay(base.sleeve_results, bars)
            row = {
                "risk": risk_name,
                "method": method,
                **{key: float(value) for key, value in table.loc[method].items()},
                "annual_vol": annual_vol(out),
                "rebalances": int(out["rebalanced"].sum()),
                "cost": float(out["cost"].sum()),
            }
            if risk is not None:
                row["mean_multiplier"] = float(out["risk_multiplier"].mean())
            rows.append(row)
            reports[f"{risk_name}/{method}"] = replay.allocation_report
            log_trial(
                TRIALS,
                kind="portfolio_compare",
                params={
                    "weight_method": method,
                    "risk": risk_name,
                    "lookback": base.lookback,
                    "schedule": base.schedule,
                    "drift_threshold": base.drift_threshold,
                },
                metrics=row,
                data_hash=data_hash,
                notes="research period only; 04_allocation.py",
            )
            log(json.dumps(row))
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "allocation_compare.csv", index=False)
    hrp = reports["none/hrp"]
    inv = reports["none/inverse_vol"]
    weight_cols = [c for c in hrp.columns if c.endswith("_weight")]
    common = hrp.index.intersection(inv.index)
    max_gap = float(np.abs(hrp.loc[common, weight_cols] - inv.loc[common, weight_cols]).max().max())
    hrp.to_csv(RESULTS / "allocation_report_hrp.csv")
    payload = {
        "data_hash": data_hash,
        "period": [str(start_ts), str(holdout_start)],
        "reference_total_return": reference_return,
        "previous_total_return": previous["total_return"],
        "hrp_vs_inverse_vol_max_weight_gap": max_gap,
        "rows": rows,
    }
    (RESULTS / "allocation_compare.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    )
    log("done")


if __name__ == "__main__":
    main()
