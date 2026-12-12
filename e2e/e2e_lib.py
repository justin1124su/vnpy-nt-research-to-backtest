"""Shared research / backtest steps for the vnpy-nt end-to-end run."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import vnpy_nt.portfolio as _portfolio_module
from strategies import FastInitDoubleMaStrategy, XsLongShortStrategy
from vnpy.alpha import AlphaLab
from vnpy.alpha.dataset.datasets.alpha_158 import Alpha158
from vnpy.trader.constant import Interval
from vnpy_nt.alpha import BacktestingEngine as AlphaEngine
from vnpy_nt.costs import _bar_frame, apply_costs, cost_sensitivity, funding_cashflows, impact_costs
from vnpy_nt.cta import BacktestingEngine as CtaEngine
from vnpy_nt.data import to_alpha_frame, to_alpha_lab, to_bar_data
from vnpy_nt.portfolio import PortfolioAllocator, Sleeve
from vnpy_nt.research import (
    LgbAlphaPipeline,
    LinearAlphaPipeline,
    WalkForwardSplitter,
    factor_report,
)
from vnpy_nt.snapshot import read_snapshot
from vnpy_nt.universe import pit_universe

ROOT = Path(__file__).resolve().parent
EXCHANGE = ".GLOBAL"
UNIVERSE = {"top_n": 50, "lookback": 30, "rebalance_every": 7, "exit_rank": 70, "min_history": 30}
SPLIT = {
    "train_len": 365,
    "test_len": 30,
    "step": 30,
    "expanding": False,
    "label_horizon": 3,
    "embargo": 1,
    "min_train": 365,
}
LINEAR = {"model": "ridge", "alpha": 10.0, "corr_threshold": 0.7, "ic_min": 0.005}
LGB = {
    "params": {
        "num_threads": int(os.environ.get("E2E_WORKERS", "32")),
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 10.0,
    },
    "num_boost_round": 600,
    "early_stopping_rounds": 50,
    "valid_len": 60,
    "label_transform": "cs_rank",
}
STRATEGY_SETTING = {"top_k": 10, "gross": 1.0, "rebalance_days": 3, "price_add": 0.05}
RATE = 0.0005
IMPACT_COEF = 0.03
DELIST_PENALTY = 0.1
CAPITAL = 1_000_000
CUSTOM_FACTORS = {
    "mom_20": ("close / ts_delay(close, 20) - 1", "20 日動能", ["close"]),
    "rev_5": ("-(close / ts_delay(close, 5) - 1)", "5 日反轉", ["close"]),
    "vol_20": ("ts_std(close / ts_delay(close, 1) - 1, 20)", "20 日報酬波動", ["close"]),
    "vwap_dev": ("close / vwap - 1", "收盤相對 VWAP 偏離", ["close", "vwap"]),
}
ALPHA_COLUMNS = ["datetime", "vt_symbol", "open", "high", "low", "close", "volume", "vwap"]


def load_panel(folder: Path) -> pd.DataFrame:
    frames = [pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))]
    frames = [frame for frame in frames if not frame.empty]
    panel = pd.concat(frames, ignore_index=True)
    panel["ts"] = pd.to_datetime(panel["ts"], utc=True).dt.as_unit("ns")
    return panel.sort_values(["symbol", "ts"], kind="stable").reset_index(drop=True)


_TRUE_LAST_BARS: dict | None = None


def true_last_bars() -> dict:
    """Each symbol's last real 1d bar in the full (unsealed) 1d snapshot, as BarData datetime."""
    global _TRUE_LAST_BARS
    if _TRUE_LAST_BARS is None:
        d1, _ = read_snapshot(ROOT / "snapshots" / "bars_1d")
        d1["ts"] = pd.to_datetime(d1["ts"], utc=True).dt.as_unit("ns")
        d1 = mark_dead_bars(d1)
        last = d1.loc[d1["close"].notna()].groupby("symbol").tail(1)
        _TRUE_LAST_BARS = {bar.vt_symbol: bar.datetime for bar in to_bar_data(last, "1d")}
    return _TRUE_LAST_BARS


def naive(ts: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_convert("UTC").tz_localize(None)


def universe(d1: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pit_universe(d1, **UNIVERSE)


def custom_factors(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.sort_values(["vt_symbol", "datetime"], kind="stable")
    grouped = data.groupby("vt_symbol", sort=False)["close"]
    out = data[["datetime", "vt_symbol"]].copy()
    out["mom_20"] = data["close"] / grouped.shift(20) - 1
    out["rev_5"] = -(data["close"] / grouped.shift(5) - 1)
    returns = grouped.pct_change(fill_method=None)
    out["vol_20"] = (
        returns.groupby(data["vt_symbol"], sort=False)
        .rolling(20, min_periods=15)
        .std()
        .reset_index(level=0, drop=True)
    )
    out["vwap_dev"] = data["close"] / data["vwap"] - 1
    return out.replace([np.inf, -np.inf], np.nan)


def single_factor(name: str):
    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        return custom_factors(frame)[["datetime", "vt_symbol", name]]

    return compute


def alpha158(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    dates = sorted(frame["datetime"].unique())
    third = len(dates) // 3
    dataset = Alpha158(
        pl.from_pandas(frame[ALPHA_COLUMNS], nan_to_null=True),
        train_period=(str(dates[0]), str(dates[third])),
        valid_period=(str(dates[third + 1]), str(dates[2 * third])),
        test_period=(str(dates[2 * third + 1]), str(dates[-1])),
    )
    dataset.prepare_data(max_workers=int(os.environ.get("E2E_WORKERS", "32")))
    names = list(dataset.feature_expressions)
    raw = dataset.raw_df.to_pandas()
    raw["datetime"] = pd.to_datetime(raw["datetime"]).astype("datetime64[ns]")
    return raw[["datetime", "vt_symbol", *names, "label"]], names


def build_panel(d1: pd.DataFrame, membership: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    ever = membership.loc[membership["member"], "symbol"].unique()
    sub = d1.loc[d1["symbol"].isin(ever)].sort_values(["symbol", "ts"], kind="stable")
    alpha = to_alpha_frame(sub, "1d").reset_index(drop=True)
    alpha["datetime"] = alpha["datetime"].astype("datetime64[ns]")
    alpha["ts"] = sub["ts"].to_numpy()
    alpha["symbol"] = sub["symbol"].to_numpy()
    alpha = alpha.merge(
        membership[["ts", "symbol", "member"]],
        on=["ts", "symbol"],
        how="left",
        validate="one_to_one",
    )
    alpha["member"] = alpha["member"].fillna(False).astype(bool)
    features158, names158 = alpha158(alpha)
    custom = custom_factors(alpha[ALPHA_COLUMNS])
    panel = alpha[["datetime", "vt_symbol", "symbol", "ts", "close", "member"]].merge(
        features158, on=["datetime", "vt_symbol"], how="left", validate="one_to_one"
    )
    panel = panel.merge(custom, on=["datetime", "vt_symbol"], how="left", validate="one_to_one")
    features = [*names158, *CUSTOM_FACTORS]
    members = panel["member"].to_numpy()
    values = panel.loc[members, features].replace([np.inf, -np.inf], np.nan)
    ranked = values.groupby(panel.loc[members, "datetime"]).rank(pct=True) - 0.5
    normalized = np.zeros((len(panel), len(features)), dtype="float64")
    normalized[members] = ranked.fillna(0.0).to_numpy()
    panel = pd.concat(
        [
            panel.drop(columns=features),
            pd.DataFrame(normalized, columns=features, index=panel.index),
        ],
        axis=1,
    )
    label = panel["label"].replace([np.inf, -np.inf], np.nan)
    panel["label"] = label.where(panel["member"])
    return panel, features


def run_model(panel: pd.DataFrame, features: list[str], model: str):
    splitter = WalkForwardSplitter(**SPLIT)
    frame = panel[["datetime", "vt_symbol", *features, "label"]]
    if model == "linear":
        return LinearAlphaPipeline(splitter, **LINEAR).run(frame, features)
    if model == "lgb":
        return LgbAlphaPipeline(splitter, **LGB).run(frame, features)
    raise ValueError(model)


def member_signals(
    signals: pd.DataFrame, panel: pd.DataFrame, start=None, end=None
) -> pd.DataFrame:
    frame = signals.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"]).astype("datetime64[ns]")
    frame = frame.merge(
        panel[["datetime", "vt_symbol", "member"]], on=["datetime", "vt_symbol"], how="inner"
    )
    frame = frame.loc[frame["member"]].drop(columns="member")
    if start is not None:
        frame = frame.loc[frame["datetime"] >= start]
    if end is not None:
        frame = frame.loc[frame["datetime"] < end]
    return frame.dropna(subset=["signal"]).reset_index(drop=True)


def score(factor: pd.DataFrame, panel: pd.DataFrame, column: str = "signal") -> dict:
    closes = panel[["datetime", "vt_symbol", "close"]]
    data = factor[["datetime", "vt_symbol", column]].rename(columns={column: "factor"})
    result = {}
    for horizon in (1, 3):
        report = factor_report(data, closes, horizon=horizon, n_quantiles=5)
        quantiles = report.quantile_returns.groupby("quantile")["return"].mean()
        result[f"h{horizon}"] = {
            "summary": report.summary,
            "quantile_mean": {str(key): float(value) for key, value in quantiles.items()},
            "long_short_mean": float(report.long_short["long_short"].mean()),
            "top_turnover_mean": float(report.top_turnover.mean()),
            "days": int(report.daily_ic.shape[0]),
        }
    return result


def impact_with_stale_fills(
    trades, bars, *, sizes, coef, exponent=0.5, interval, max_participation=0.1
):
    """impact_costs, but price fills on a missing bar against the symbol's last traded bar.

    vn.py alpha fills an order sent on day t against a flat fill bar when day t+1 has no bar
    (e.g. delisting); the stock impact_costs leaves those rows NaN and the overlay raises.
    """
    trades = list(trades)
    rows = impact_costs(
        trades,
        bars,
        sizes=sizes,
        coef=coef,
        exponent=exponent,
        interval=interval,
        max_participation=max_participation,
    )
    rows["stale_fill"] = False
    missing = rows.index[rows["missing_bar"].astype(bool)]
    if len(missing) == 0:
        return rows
    frame = _bar_frame(bars, interval)
    frame = frame.loc[frame["quote_volume"] > 0].sort_values(["symbol", "ts"])
    for index in missing:
        row = rows.loc[index]
        prior = frame.loc[(frame["symbol"] == row["symbol"]) & (frame["ts"] <= row["datetime"])]
        if prior.empty:
            continue
        participation = float(row["notional"]) / float(prior["quote_volume"].iloc[-1])
        rows.loc[index, ["participation", "cost"]] = [
            participation,
            float(row["notional"]) * coef * participation**exponent,
        ]
        rows.loc[index, "over_limit"] = participation > max_participation
        rows.loc[index, ["missing_bar", "stale_fill"]] = [False, True]
    return rows


_portfolio_module.impact_costs = impact_with_stale_fills


def mark_dead_bars(d1: pd.DataFrame) -> pd.DataFrame:
    """Vision keeps flat zero-volume bars after a contract stops trading; treat them as gaps."""
    frame = d1.copy()
    dead = frame["close"].notna() & ~(frame["volume"] > 0)
    frame.loc[
        dead,
        ["open", "high", "low", "close", "vwap"]
        if "vwap" in frame
        else ["open", "high", "low", "close"],
    ] = np.nan
    frame.loc[dead, ["volume", "quote_volume"]] = 0.0
    frame.loc[dead, "is_gap"] = True
    frame.attrs["dead_bars"] = int(dead.sum())
    frame.attrs["dead_symbols"] = int(frame.loc[dead, "symbol"].nunique())
    return frame


def perf(pnl: pd.Series, capital: float = CAPITAL) -> dict:
    pnl = pd.Series(pnl, dtype="float64").fillna(0.0)
    equity = capital + pnl.cumsum()
    returns = pnl / equity.shift(1).fillna(capital)
    vol = returns.std() * math.sqrt(365)
    annual = returns.mean() * 365
    return {
        "total_return": float(equity.iloc[-1] / capital - 1),
        "annual_return": float(annual),
        "annual_vol": float(vol),
        "sharpe": float(annual / vol) if vol > 0 else float("nan"),
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "days": int(len(pnl)),
    }


def _window(frame: pd.DataFrame, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
    return frame.loc[(frame["ts"] > start_ts) & (frame["ts"] <= end_ts)]


def contracts(lab: AlphaLab, symbols: list[str]) -> None:
    lab.contract_path.write_text(
        json.dumps(
            {
                f"{symbol}{EXCHANGE}": {
                    "long_rate": RATE,
                    "short_rate": RATE,
                    "size": 1,
                    "pricetick": 0,
                }
                for symbol in symbols
            }
        ),
        encoding="utf-8",
    )


def alpha_backtest(
    d1: pd.DataFrame,
    h1: pd.DataFrame,
    funding: pd.DataFrame,
    signals: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    lab_dir: Path,
    hypothesis: Path,
    data_hash: str | None,
) -> dict:
    """Backtest bars with close ts in (start_ts, end_ts]; overlay funding and impact."""
    symbols = sorted({value.split(".")[0] for value in signals["vt_symbol"].unique()})
    bars_frame = _window(d1.loc[d1["symbol"].isin(symbols)], start_ts, end_ts)
    bars = to_bar_data(bars_frame, "1d")
    lab = AlphaLab(str(lab_dir))
    to_alpha_lab(lab, bars)
    contracts(lab, symbols)
    engine = AlphaEngine(lab, delist_penalty=DELIST_PENALTY, unsealed_last_bars=true_last_bars())
    engine.data_hash = data_hash
    engine.set_hypothesis(hypothesis)
    engine.set_parameters(
        vt_symbols=[f"{symbol}{EXCHANGE}" for symbol in symbols],
        interval=Interval.DAILY,
        start=min(bar.datetime for bar in bars),
        end=max(bar.datetime for bar in bars),
        capital=CAPITAL,
        annual_days=365,
    )
    engine.add_strategy(
        XsLongShortStrategy,
        dict(STRATEGY_SETTING),
        pl.from_pandas(signals[["datetime", "vt_symbol", "signal"]]),
    )
    engine.set_history(bars)
    engine.run_backtesting()
    daily = engine.calculate_result()
    engine.calculate_statistics()
    trades = list(engine.trades.values())
    marks = _window(h1.loc[h1["symbol"].isin(symbols)], start_ts - pd.Timedelta(days=1), end_ts)
    fund_window = funding.loc[
        funding["symbol"].isin(symbols) & (funding["ts"] > start_ts) & (funding["ts"] <= end_ts)
    ]
    funding_rows = funding_cashflows(
        trades, fund_window, marks[["symbol", "ts", "close"]], sizes=1.0, interval="1h"
    )
    impact_rows = impact_with_stale_fills(
        trades, bars_frame, sizes=1.0, coef=IMPACT_COEF, interval="1d", max_participation=0.1
    )
    missing = (
        impact_rows.loc[impact_rows["missing_bar"]]
        if "missing_bar" in impact_rows
        else impact_rows.iloc[:0]
    )
    if len(missing):
        keys = {(sym, ts) for sym, ts in zip(bars_frame["symbol"], bars_frame["ts"], strict=True)}
        detail = []
        for row in missing.itertuples(index=False):
            sym = str(row.symbol)
            near = d1.loc[
                (d1["symbol"] == sym)
                & (d1["ts"] >= row.datetime - pd.Timedelta(days=2))
                & (d1["ts"] <= row.datetime + pd.Timedelta(days=3))
            ]
            detail.append(
                {
                    "row": row._asdict(),
                    "in_window": (sym, row.datetime + pd.Timedelta(days=1)) in keys,
                    "nearby": near[["ts", "close", "volume", "quote_volume", "is_gap"]].to_dict(
                        orient="records"
                    ),
                }
            )
        Path(lab_dir).parent.mkdir(parents=True, exist_ok=True)
        (Path(lab_dir).parent / "impact_missing.json").write_text(
            json.dumps(detail, indent=2, default=str)
        )
    adjusted = apply_costs(daily, funding=funding_rows, impact=impact_rows)
    frame = adjusted.to_pandas() if isinstance(adjusted, pl.DataFrame) else adjusted
    notional = sum(abs(trade.price * trade.volume) for trade in trades)
    years = max(len(frame) / 365, 1e-9)
    return {
        "daily": frame,
        "metrics": {
            "gross": perf(frame["total_pnl"]),
            "after_fees": perf(frame["total_pnl"] - frame["commission"]),
            "after_all_costs": perf(frame["net_pnl"]),
            "commission": float(frame["commission"].sum()),
            "funding": float(frame["funding"].sum()),
            "impact": float(frame["impact"].sum()),
            "delist": float(frame["delist_cost"].sum()) if "delist_cost" in frame else 0.0,
            "delisted": {key: str(value) for key, value in engine.delisted.items()},
            "n_trades": len(trades),
            "stale_fill_trades": int(impact_rows["stale_fill"].sum()),
            "annual_turnover_x": float(notional / CAPITAL / years),
            "funding_rows": int(len(funding_rows)),
            "funding_stale_rows": int(funding_rows["mark_stale"].sum())
            if "mark_stale" in funding_rows
            else 0,
            "impact_over_limit": int(impact_rows["over_limit"].sum())
            if "over_limit" in impact_rows
            else 0,
            "cost_sensitivity": cost_sensitivity(frame, capital=CAPITAL).to_dict(orient="records"),
        },
        "lab": lab,
        "bars": bars,
        "trades": trades,
        "funding_rows": funding_rows,
        "impact_rows": impact_rows,
    }


def cta_backtest(d1, start_ts, end_ts, *, hypothesis: Path, data_hash: str | None) -> dict:
    bars = to_bar_data(_window(d1.loc[d1["symbol"] == "BTCUSDT"], start_ts, end_ts), "1d")
    engine = CtaEngine()
    engine.data_hash = data_hash
    engine.set_hypothesis(hypothesis)
    engine.set_parameters(
        vt_symbol=f"BTCUSDT{EXCHANGE}",
        interval=Interval.DAILY,
        start=bars[0].datetime,
        end=bars[-1].datetime,
        rate=RATE,
        slippage=0,
        size=1,
        pricetick=0,
        capital=CAPITAL,
        annual_days=365,
    )
    engine.add_strategy(FastInitDoubleMaStrategy, {"fast_window": 10, "slow_window": 20})
    engine.set_history(bars)
    engine.run_backtesting()
    daily = engine.calculate_result()
    engine.calculate_statistics()
    return {"metrics": perf(daily["net_pnl"]), "n_trades": len(engine.trades)}


def make_allocator(
    alpha_run: dict,
    signals: pd.DataFrame,
    funding: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    hypotheses: dict[str, Path],
) -> PortfolioAllocator:
    bars = alpha_run["bars"]
    symbols = sorted({bar.vt_symbol for bar in bars})
    if f"BTCUSDT{EXCHANGE}" not in symbols:
        raise ValueError("BTCUSDT bars are required for the CTA sleeve")
    window = {
        "interval": Interval.DAILY,
        "start": min(b.datetime for b in bars),
        "end": max(b.datetime for b in bars),
    }
    sleeves = [
        Sleeve(
            name="cta_btc",
            kind="cta",
            strategy_class=FastInitDoubleMaStrategy,
            setting={"fast_window": 10, "slow_window": 20},
            symbols=[f"BTCUSDT{EXCHANGE}"],
            base_capital=CAPITAL,
            engine_parameters={**window, "pricetick": 0},
            hypothesis=hypotheses["cta"],
        ),
        Sleeve(
            name="xs_alpha",
            kind="alpha",
            strategy_class=XsLongShortStrategy,
            setting=dict(STRATEGY_SETTING),
            symbols=symbols,
            base_capital=CAPITAL,
            engine_parameters={
                **window,
                "lab": alpha_run["lab"],
                "signal_df": pl.from_pandas(signals[["datetime", "vt_symbol", "signal"]]),
                "delist_penalty": DELIST_PENALTY,
                "unsealed_last_bars": true_last_bars(),
            },
            hypothesis=hypotheses["alpha"],
        ),
    ]
    fund_window = funding.loc[(funding["ts"] > start_ts) & (funding["ts"] <= end_ts)]
    return PortfolioAllocator(
        sleeves,
        weight_method="risk_parity",
        schedule="M",
        lookback=60,
        drift_threshold=0.1,
        rate=RATE,
        slippage=0.0,
        size=1.0,
        funding=fund_window,
        impact_coef=IMPACT_COEF,
    )


def portfolio(
    d1: pd.DataFrame,
    alpha_run: dict,
    signals: pd.DataFrame,
    funding: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    hypotheses: dict[str, Path],
    data_hash: str | None,
    trials_log: Path | None,
) -> dict:
    bars = alpha_run["bars"]
    allocator = make_allocator(alpha_run, signals, funding, start_ts, end_ts, hypotheses=hypotheses)
    out = allocator.run(bars, data_hash=data_hash, trials_log=trials_log)
    capital = 2 * CAPITAL
    equity = out["equity"]
    returns = equity.pct_change().fillna(equity.iloc[0] / capital - 1)
    vol = returns.std() * math.sqrt(365)
    return {
        "frame": out,
        "metrics": {
            "total_return": float(equity.iloc[-1] / capital - 1),
            "annual_return": float(returns.mean() * 365),
            "annual_vol": float(vol),
            "sharpe": float(returns.mean() * 365 / vol) if vol > 0 else float("nan"),
            "max_drawdown": float((equity / equity.cummax() - 1).min()),
            "rebalances": int(out["rebalanced"].sum()),
            "funding": float(out["funding"].sum()) if "funding" in out else None,
            "impact": float(out["impact"].sum()) if "impact" in out else None,
            "delist": float(out["delist"].sum()) if "delist" in out else None,
            "cost": float(out["cost"].sum()),
        },
    }


def evaluate_period(
    d1: pd.DataFrame,
    h1: pd.DataFrame,
    funding: pd.DataFrame,
    eval_start: pd.Timestamp,
    model: str,
    *,
    work_dir: Path,
    hypotheses: dict[str, Path],
    data_hash: str | None,
) -> dict:
    """Score the frozen procedure on bars with close ts > eval_start (warmup uses earlier rows)."""
    end_ts = d1["ts"].max()
    membership, _ = universe(d1)
    panel, features = build_panel(d1, membership)
    result = run_model(panel, features, model)
    signals = member_signals(result.signals, panel, start=naive(eval_start))
    scored = score(signals, panel)
    run = alpha_backtest(
        d1,
        h1,
        funding,
        signals,
        eval_start,
        end_ts,
        lab_dir=work_dir / "lab",
        hypothesis=hypotheses["alpha"],
        data_hash=data_hash,
    )
    cta = cta_backtest(d1, eval_start, end_ts, hypothesis=hypotheses["cta"], data_hash=data_hash)
    combo = portfolio(
        d1,
        run,
        signals,
        funding,
        eval_start,
        end_ts,
        hypotheses=hypotheses,
        data_hash=data_hash,
        trials_log=None,
    )
    return {
        "model": model,
        "eval_start": str(eval_start),
        "eval_end": str(end_ts),
        "n_signal_days": int(signals["datetime"].nunique()),
        "score": scored,
        "alpha_backtest": run["metrics"],
        "cta": cta,
        "portfolio": combo["metrics"],
    }
