"""Stage 2: snapshot -> holdout lock -> universe -> factors/registry -> WF models -> backtests."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import e2e_lib as lib
import pandas as pd
from vnpy_nt import FactorCard, FactorRegistry, validate_hypothesis
from vnpy_nt.holdout import assert_before_holdout, lock_holdout
from vnpy_nt.snapshot import read_snapshot, write_snapshot

ROOT = lib.ROOT
RESULTS = ROOT / "results"
HYPOTHESES = {"alpha": ROOT / "hypotheses" / "XS-001.md", "cta": ROOT / "hypotheses" / "CTA-001.md"}
TRIALS = Path(os.environ["VNPY_NT_TRIALS_LOG"])


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def dump(name: str, payload) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def snapshot(frame: pd.DataFrame, name: str, interval: str) -> tuple[pd.DataFrame, str]:
    path = ROOT / "snapshots" / name
    if not path.exists():
        write_snapshot(frame, ROOT / "snapshots", name, interval=interval, source="binance_vision")
    data, manifest = read_snapshot(path)
    return data, manifest.sha256


def holdout(frame: pd.DataFrame, name: str, interval: str) -> pd.DataFrame:
    lock_path = ROOT / "holdout" / f"{name}.lock.json"
    if lock_path.exists():
        if not (ROOT / "holdout" / name).exists():
            raise RuntimeError(
                f"{lock_path.name} 沒有對應的封存資料；全新重跑前請先刪除 "
                "holdout/、results/、snapshots/ 與 trials_log.csv"
            )
        lock = json.loads(lock_path.read_text())
        boundary = pd.Timestamp(lock["holdout_start"])
        return frame.loc[pd.to_datetime(frame["ts"], utc=True) <= boundary].copy()
    research, _ = lock_holdout(
        frame, ROOT / "holdout", name, days=365, interval=interval, time_col="ts"
    )
    return research


def main() -> None:
    for path in HYPOTHESES.values():
        validate_hypothesis(path)
    log("load per-symbol panels")
    d1_all, d1_hash = snapshot(lib.load_panel(ROOT / "data" / "1d"), "bars_1d", "1d")
    h1_all, h1_hash = snapshot(lib.load_panel(ROOT / "data" / "1h"), "bars_1h", "1h")
    funding_all = lib.load_panel(ROOT / "data" / "funding")
    funding_all, funding_hash = snapshot(funding_all, "funding", "8h")
    data_hash = hashlib.sha256(f"{d1_hash}:{h1_hash}:{funding_hash}".encode()).hexdigest()
    log(
        f"rows 1d={len(d1_all)} 1h={len(h1_all)} funding={len(funding_all)} "
        f"symbols={d1_all.symbol.nunique()}"
    )

    d1 = holdout(d1_all, "e2e_demo_1d", "1d")
    h1 = holdout(h1_all, "e2e_demo_1h", "1h")
    funding = holdout(funding_all, "e2e_demo_funding", "1h")
    lock = json.loads((ROOT / "holdout" / "e2e_demo_1d.lock.json").read_text())
    holdout_start = pd.Timestamp(lock["holdout_start"])
    research_start = d1["ts"].min()
    log(f"research {research_start} -> {holdout_start}; holdout -> {lock['holdout_end']}")
    from vnpy_nt.holdout import load_lock

    assert_before_holdout(
        d1, load_lock(ROOT / "holdout", "e2e_demo_1d"), time_col="ts", interval="1d"
    )

    d1 = lib.mark_dead_bars(d1)
    log(
        f"zero-volume bars masked as gaps: {d1.attrs['dead_bars']} rows / "
        f"{d1.attrs['dead_symbols']} symbols"
    )
    log("PIT universe")
    membership, audit = lib.universe(d1)
    members = membership.loc[membership["member"]]
    universe_info = {
        "params": lib.UNIVERSE,
        "symbols_listed": int(d1["symbol"].nunique()),
        "symbols_ever_member": int(members["symbol"].nunique()),
        "n_symbols_ever": audit.attrs.get("n_symbols_ever"),
        "n_delisted": audit.attrs.get("n_delisted"),
        "mean_members": float(audit["n_members"].mean()),
    }
    log(json.dumps(universe_info))

    log("panel: Alpha158 + custom factors")
    panel, features = lib.build_panel(d1, membership)
    log(f"panel rows={len(panel)} features={len(features)} member_rows={int(panel.member.sum())}")

    log("factor registry + perturbation checks + factor_report")
    registry = FactorRegistry(ROOT / "factors.json")
    alpha_frame = lib.to_alpha_frame(
        d1.loc[d1["symbol"].isin(members["symbol"].unique())], "1d"
    ).reset_index(drop=True)
    days = sorted(alpha_frame["datetime"].unique())
    cutoffs = [days[len(days) // 3], days[2 * len(days) // 3]]
    raw_factors = lib.custom_factors(alpha_frame)
    member_keys = panel.loc[panel["member"], ["datetime", "vt_symbol"]]
    factor_results = {}
    for name, (expression, description, inputs) in lib.CUSTOM_FACTORS.items():
        try:
            registry.get(name)
        except KeyError:
            registry.register(
                FactorCard(
                    name=name,
                    expression=expression,
                    description=description,
                    inputs=inputs,
                    lag_bars=0,
                    horizon_bars=1,
                )
            )
        report = registry.check(name, lib.single_factor(name), alpha_frame, cutoffs)
        values = raw_factors[["datetime", "vt_symbol", name]].merge(
            member_keys, on=["datetime", "vt_symbol"]
        )
        factor_results[name] = {
            "perturbation_passed": bool(report.passed),
            **lib.score(values, panel, name),
        }
        log(
            f"{name}: passed={report.passed} "
            f"rank_ic_h1={factor_results[name]['h1']['summary']['rank_ic']['mean']:.4f}"
        )
    dump("factors.json", factor_results)

    log("walk-forward models")
    model_results, signals = {}, {}
    for model in ("linear", "lgb"):
        started = time.time()
        result = lib.run_model(panel, features, model)
        oos = lib.member_signals(result.signals, panel)
        signals[model] = oos
        model_results[model] = {
            "folds": len(result.folds),
            "oos_start": str(oos["datetime"].min()),
            "oos_end": str(oos["datetime"].max()),
            "seconds": round(time.time() - started, 1),
            **lib.score(oos, panel),
        }
        if model == "linear":
            model_results[model]["selected_features_last_fold"] = list(
                result.folds[-1].selected_features
            )
        else:
            importance = pd.Series(result.folds[-1].feature_importance).sort_values(ascending=False)
            model_results[model]["top_features_last_fold"] = importance.head(15).round(1).to_dict()
        log(
            f"{model}: folds={len(result.folds)} "
            f"rank_ic_h1={model_results[model]['h1']['summary']['rank_ic']['mean']:.4f}"
        )
    dump("models.json", model_results)
    chosen = max(
        model_results, key=lambda key: model_results[key]["h1"]["summary"]["rank_ic"]["mean"]
    )
    log(f"chosen model: {chosen}")

    for name, frame in signals.items():
        frame.to_parquet(RESULTS / f"signals_{name}.parquet")
    oos = signals[chosen]
    start_ts = pd.Timestamp(oos["datetime"].min()).tz_localize("UTC")
    log("alpha backtest with funding + impact")
    run = lib.alpha_backtest(
        d1,
        h1,
        funding,
        oos,
        start_ts,
        holdout_start,
        lab_dir=ROOT / "work" / "lab_research",
        hypothesis=HYPOTHESES["alpha"],
        data_hash=data_hash,
    )
    run["daily"].to_csv(RESULTS / "alpha_daily.csv")
    cta = lib.cta_backtest(
        d1, start_ts, holdout_start, hypothesis=HYPOTHESES["cta"], data_hash=data_hash
    )
    log("portfolio: risk parity CTA + XS alpha")
    combo = lib.portfolio(
        d1,
        run,
        oos,
        funding,
        start_ts,
        holdout_start,
        hypotheses=HYPOTHESES,
        data_hash=data_hash,
        trials_log=TRIALS,
    )
    combo["frame"].to_csv(RESULTS / "portfolio_daily.csv")
    dump(
        "backtest.json",
        {
            "chosen_model": chosen,
            "alpha": run["metrics"],
            "cta": cta,
            "portfolio": combo["metrics"],
        },
    )

    log("dry run of the holdout procedure on the last 120 research days")
    dry_start = holdout_start - pd.Timedelta(days=120)
    dry = lib.evaluate_period(
        d1,
        h1,
        funding,
        dry_start,
        chosen,
        work_dir=ROOT / "work" / "dry_run",
        hypotheses=HYPOTHESES,
        data_hash=data_hash,
    )
    dump("dry_run.json", dry)
    dump(
        "research_summary.json",
        {
            "data_hash": data_hash,
            "snapshots": {"1d": d1_hash, "1h": h1_hash, "funding": funding_hash},
            "holdout": lock,
            "universe": universe_info,
            "dead_bars": {
                "rows": d1.attrs.get("dead_bars"),
                "symbols": d1.attrs.get("dead_symbols"),
            },
            "chosen_model": chosen,
        },
    )
    log("done")


if __name__ == "__main__":
    main()
