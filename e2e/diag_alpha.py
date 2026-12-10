"""Diagnose the research-period alpha backtest (research partition only, no holdout rows)."""

import json

import e2e_lib as lib
import pandas as pd

ROOT = lib.ROOT
summary = json.loads((ROOT / "results" / "research_summary.json").read_text())
cut = pd.Timestamp(summary["holdout"]["holdout_start"])
d1 = lib.load_panel(ROOT / "data" / "1d")
d1 = lib.mark_dead_bars(d1.loc[d1["ts"] <= cut])
h1 = lib.load_panel(ROOT / "data" / "1h")
h1 = h1.loc[h1["ts"] <= cut]
fu = lib.load_panel(ROOT / "data" / "funding")
fu = fu.loc[fu["ts"] <= cut]
sig = pd.read_parquet(ROOT / "results" / "signals_lgb.parquet")
start = pd.Timestamp(sig["datetime"].min()).tz_localize("UTC")
run = lib.alpha_backtest(
    d1,
    h1,
    fu,
    sig,
    start,
    cut,
    lab_dir=ROOT / "work" / "lab_diag",
    hypothesis=ROOT / "hypotheses" / "XS-001.md",
    data_hash=None,
)
tr = pd.DataFrame(
    [
        {
            "dt": t.datetime,
            "sym": t.symbol,
            "qty": t.volume if t.direction.name == "LONG" else -t.volume,
            "px": t.price,
        }
        for t in run["trades"]
    ]
)
tr["dt"] = pd.to_datetime(tr["dt"], utc=True)
closes = d1.pivot_table(index="ts", columns="symbol", values="close").ffill()
pos = tr.groupby(["dt", "sym"])["qty"].sum().unstack(fill_value=0).cumsum()
pos.index = pos.index + pd.Timedelta(days=1)
pos = pos.reindex(closes.index).ffill().fillna(0).loc[pos.index.min() :]
notional = pos * closes[pos.columns].reindex(pos.index)
out = {}
out["gross_notional"] = notional.abs().sum(axis=1).describe().round(0).to_dict()
out["long_notional"] = notional.clip(lower=0).sum(axis=1).describe().round(0).to_dict()
out["short_notional"] = notional.clip(upper=0).sum(axis=1).describe().round(0).to_dict()
out["n_positions"] = (pos.abs() > 0).sum(axis=1).describe().round(1).to_dict()
daily = run["daily"]
equity = lib.CAPITAL + daily["net_pnl"].cumsum()
out["equity_min"] = float(equity.min())
fr = run["funding_rows"].copy()
out["funding_columns"] = list(fr.columns)
out["funding_head"] = fr.head(3).to_dict(orient="records")
sym_col = "symbol" if "symbol" in fr else fr.columns[1]
out["funding_by_symbol_top_paid"] = (
    fr.groupby(sym_col)["cashflow"].sum().sort_values().head(12).round(0).to_dict()
)
out["funding_by_symbol_top_recv"] = (
    fr.groupby(sym_col)["cashflow"].sum().sort_values().tail(5).round(0).to_dict()
)
if "position" in fr:
    fr["side"] = fr["position"].gt(0).map({True: "long", False: "short"})
    out["funding_by_side"] = fr.groupby("side")["cashflow"].agg(["sum", "count"]).round(0).to_dict()
if "rate" in fr:
    out["rate_abs_quantiles"] = fr["rate"].abs().quantile([0.5, 0.9, 0.99, 1.0]).to_dict()
    out["worst_rows"] = fr.nsmallest(8, "cashflow").to_dict(orient="records")
out["funding_by_year"] = (
    fr.groupby(pd.to_datetime(fr[fr.columns[0]], utc=True).dt.year)["cashflow"]
    .sum()
    .round(0)
    .to_dict()
)
(ROOT / "results" / "diag_alpha.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str)[:6000])
