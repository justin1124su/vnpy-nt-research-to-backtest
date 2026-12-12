"""Stage 3: one-time holdout evaluation of the frozen procedure."""

from __future__ import annotations

import json
import os
from pathlib import Path

import e2e_lib as lib
import pandas as pd
from vnpy_nt import evaluate_holdout
from vnpy_nt.snapshot import read_snapshot

ROOT = lib.ROOT
HYPOTHESES = {"alpha": ROOT / "hypotheses" / "XS-001.md", "cta": ROOT / "hypotheses" / "CTA-001.md"}


def main() -> None:
    summary = json.loads((ROOT / "results" / "research_summary.json").read_text())
    holdout_start = pd.Timestamp(summary["holdout"]["holdout_start"])
    d1_all, _ = read_snapshot(ROOT / "snapshots" / "bars_1d")
    h1_all, _ = read_snapshot(ROOT / "snapshots" / "bars_1h")
    f_all, _ = read_snapshot(ROOT / "snapshots" / "funding")
    for frame in (d1_all, h1_all, f_all):
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True).dt.as_unit("ns")
    d1_research = d1_all.loc[d1_all["ts"] <= holdout_start]
    h1_hold, _ = read_snapshot(ROOT / "holdout" / "e2e_demo_1h")
    f_hold, _ = read_snapshot(ROOT / "holdout" / "e2e_demo_funding")
    h1 = pd.concat([h1_all.loc[h1_all["ts"] <= holdout_start], h1_hold], ignore_index=True)
    funding = pd.concat([f_all.loc[f_all["ts"] <= holdout_start], f_hold], ignore_index=True)
    for frame in (h1, funding):
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True).dt.as_unit("ns")

    def evaluate(frame: pd.DataFrame) -> dict:
        d1 = frame.copy()
        d1["ts"] = pd.to_datetime(d1["ts"], utc=True).dt.as_unit("ns")
        d1 = d1.sort_values(["symbol", "ts"], kind="stable").reset_index(drop=True)
        d1 = lib.mark_dead_bars(d1)
        return lib.evaluate_period(
            d1,
            h1,
            funding,
            holdout_start,
            summary["chosen_model"],
            work_dir=ROOT / "work" / "holdout",
            hypotheses=HYPOTHESES,
            data_hash=summary["data_hash"],
        )

    metrics = evaluate_holdout(
        ROOT / "holdout",
        "e2e_demo_1d",
        evaluate,
        context=d1_research,
        trials_log=Path(os.environ["VNPY_NT_TRIALS_LOG"]),
    )
    (ROOT / "results" / "holdout.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=str)
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False, default=str)[:4000])


if __name__ == "__main__":
    main()
