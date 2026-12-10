"""Post-hoc funding and market-impact overlays for backtest results."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from vnpy_nt.clean import normalize_symbol


def _utc(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.as_unit("ns")


def _date_key(value: Any) -> date | None:
    if value is None or pd.isna(value):
        return None
    return _utc(value).date()


def _duration(interval: str) -> pd.Timedelta:
    durations = {
        "1m": pd.Timedelta(minutes=1),
        "1h": pd.Timedelta(hours=1),
        "1d": pd.Timedelta(days=1),
    }
    try:
        return durations[interval.lower()]
    except (AttributeError, KeyError) as exc:
        raise ValueError("interval must be one of '1m', '1h', or '1d'") from exc


def _size_map(sizes: float | dict[str, float]) -> dict[str, float] | None:
    if isinstance(sizes, Mapping):
        return {normalize_symbol(symbol): float(size) for symbol, size in sizes.items()}
    return None


def _size_for(
    symbol: str,
    sizes: float | dict[str, float],
    size_map: dict[str, float] | None,
) -> float:
    if size_map is None:
        return float(sizes)
    try:
        return size_map[symbol]
    except KeyError as exc:
        raise KeyError(f"no contract size configured for {symbol}") from exc


def _symbol(value: Any) -> str:
    if hasattr(value, "vt_symbol"):
        value = value.vt_symbol
    elif hasattr(value, "symbol"):
        value = value.symbol
    return normalize_symbol(str(value))


def _bar_frame(bars: Iterable[Any] | pd.DataFrame, interval: str) -> pd.DataFrame:
    duration = _duration(interval)
    if isinstance(bars, pd.DataFrame):
        required = {"symbol", "ts", "close"}
        missing = required.difference(bars.columns)
        if missing:
            raise ValueError(f"bars are missing columns: {', '.join(sorted(missing))}")
        frame = bars.copy()
        if "quote_volume" not in frame:
            frame["quote_volume"] = np.nan
        frame["symbol"] = frame["symbol"].map(normalize_symbol)
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True).dt.as_unit("ns")
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        frame["quote_volume"] = pd.to_numeric(frame["quote_volume"], errors="coerce")
        return frame[["symbol", "ts", "close", "quote_volume"]]

    rows = []
    for bar in bars:
        close = getattr(bar, "close_price", getattr(bar, "close", np.nan))
        quote_volume = getattr(bar, "turnover", getattr(bar, "quote_volume", np.nan))
        rows.append(
            {
                "symbol": _symbol(bar),
                "ts": _utc(bar.datetime) + duration,
                "close": float(close),
                "quote_volume": float(quote_volume),
            }
        )
    return pd.DataFrame(rows, columns=["symbol", "ts", "close", "quote_volume"])


def _trade_symbol(trade: Any) -> str:
    symbol = getattr(trade, "vt_symbol", None)
    if symbol is None:
        symbol = trade.symbol
    return normalize_symbol(symbol)


def _trade_direction_sign(trade: Any) -> float:
    direction = getattr(trade.direction, "name", str(trade.direction).rsplit(".", maxsplit=1)[-1])
    direction = direction.upper()
    if direction in {"LONG", "BUY"}:
        return 1.0
    if direction in {"SHORT", "SELL"}:
        return -1.0
    raise ValueError(f"unsupported trade direction: {trade.direction}")


def _validate_impact_parameters(
    coef: float,
    exponent: float,
    max_participation: float,
) -> None:
    if coef is None or not np.isfinite(coef) or coef < 0:
        raise ValueError("coef must be a finite non-negative number")
    if not np.isfinite(exponent) or exponent < 0:
        raise ValueError("exponent must be a finite non-negative number")
    if not np.isfinite(max_participation) or max_participation <= 0:
        raise ValueError("max_participation must be a finite positive number")


def funding_cashflows(
    trades: Iterable[Any],
    funding: pd.DataFrame,
    marks: list[Any] | pd.DataFrame,
    *,
    sizes: float | dict[str, float],
    interval: str,
) -> pd.DataFrame:
    """Calculate signed funding cashflows from positions strictly before settlement."""
    if not {"symbol", "funding_rate"}.issubset(funding.columns):
        raise ValueError("funding must contain symbol and funding_rate columns")
    if "calc_time" not in funding.columns and "ts" not in funding.columns:
        raise ValueError("funding must contain calc_time or ts")
    _duration(interval)
    size_map = _size_map(sizes)

    trades_by_symbol: dict[str, list[tuple[pd.Timestamp, float]]] = defaultdict(list)
    for trade in trades:
        symbol = _trade_symbol(trade)
        signed_volume = float(trade.volume) * _trade_direction_sign(trade)
        trades_by_symbol[symbol].append((_utc(trade.datetime), signed_volume))
    trade_lookup = {}
    for symbol, symbol_trades in trades_by_symbol.items():
        symbol_trades.sort(key=lambda item: item[0])
        trade_times = np.fromiter(
            (trade_time.value for trade_time, _ in symbol_trades),
            dtype=np.int64,
            count=len(symbol_trades),
        )
        signed_volumes = np.fromiter(
            (volume for _, volume in symbol_trades),
            dtype=float,
            count=len(symbol_trades),
        )
        cumulative_positions = np.empty(len(signed_volumes) + 1, dtype=float)
        cumulative_positions[0] = 0.0
        np.cumsum(signed_volumes, out=cumulative_positions[1:])
        trade_lookup[symbol] = (trade_times, cumulative_positions)

    mark_frame = _bar_frame(marks, interval)
    marks_by_symbol = {}
    mark_ranges = {}
    for symbol, frame in mark_frame.groupby("symbol", sort=False):
        valid = frame["ts"].notna() & np.isfinite(
            pd.to_numeric(frame["close"], errors="coerce")
        )
        ordered = frame.loc[valid].sort_values("ts", kind="stable")
        mark_times = (
            pd.to_datetime(ordered["ts"], utc=True)
            .astype("int64")
            .to_numpy(dtype=np.int64)
        )
        mark_values = ordered["close"].to_numpy(dtype=float)
        marks_by_symbol[symbol] = (mark_times, mark_values)
        if len(mark_times):
            mark_ranges[symbol] = (mark_times[0], mark_times[-1])
    rows = []
    for row in funding.itertuples(index=False):
        symbol = normalize_symbol(row.symbol)
        settlement_value = getattr(row, "ts", None)
        if settlement_value is None or pd.isna(settlement_value):
            settlement_value = getattr(row, "calc_time", None)
            if settlement_value is None or pd.isna(settlement_value):
                raise ValueError("funding settlement timestamp is missing")
            settlement = _utc(settlement_value).floor("min")
        else:
            settlement = _utc(settlement_value)
        settlement_ns = settlement.value
        mark_range = mark_ranges.get(symbol)
        if (
            mark_range is None
            or settlement_ns < mark_range[0]
            or settlement_ns > mark_range[1]
        ):
            continue
        trade_data = trade_lookup.get(symbol)
        if trade_data is None:
            position = 0.0
        else:
            trade_times, cumulative_positions = trade_data
            trade_index = np.searchsorted(
                trade_times,
                settlement_ns,
                side="left",
            )
            position = float(cumulative_positions[trade_index])
        if position == 0:
            continue
        mark = np.nan
        stale = True
        symbol_marks = marks_by_symbol.get(symbol)
        if symbol_marks is not None:
            mark_times, mark_values = symbol_marks
            mark_index = np.searchsorted(
                mark_times,
                settlement_ns,
                side="right",
            ) - 1
            if mark_index >= 0:
                mark = float(mark_values[mark_index])
                stale = mark_times[mark_index] != settlement_ns
        funding_rate = float(row.funding_rate)
        notional = position * _size_for(symbol, sizes, size_map) * mark
        cashflow = -notional * funding_rate
        rows.append(
            {
                "ts": settlement,
                "symbol": symbol,
                "position": position,
                "mark": mark,
                "mark_stale": stale,
                "funding_rate": funding_rate,
                "cashflow": cashflow,
                "date": (settlement - pd.Timedelta(microseconds=1)).date(),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "ts",
            "symbol",
            "position",
            "mark",
            "mark_stale",
            "funding_rate",
            "cashflow",
            "date",
        ],
    )


def impact_costs(
    trades: Iterable[Any],
    bars: list[Any] | pd.DataFrame,
    *,
    sizes: float | dict[str, float],
    coef: float,
    exponent: float = 0.5,
    interval: str,
    max_participation: float = 0.1,
) -> pd.DataFrame:
    """Estimate per-trade impact against the quote volume of its closing bar."""
    _validate_impact_parameters(coef, exponent, max_participation)
    duration = _duration(interval)
    bar_frame = _bar_frame(bars, interval)
    quote_volumes = {
        (row.symbol, row.ts): row.quote_volume for row in bar_frame.itertuples(index=False)
    }
    size_map = _size_map(sizes)
    rows = []
    for trade in trades:
        symbol = _trade_symbol(trade)
        trade_time = _utc(trade.datetime)
        notional = float(trade.price) * float(trade.volume) * _size_for(symbol, sizes, size_map)
        close_stamp = trade_time + duration
        quote_volume = quote_volumes.get((symbol, close_stamp), np.nan)
        missing_bar = not np.isfinite(quote_volume) or quote_volume <= 0
        if missing_bar:
            participation = np.nan
            cost = np.nan
            over_limit = False
        else:
            participation = notional / float(quote_volume)
            cost = notional * coef * participation**exponent
            over_limit = participation > max_participation
        rows.append(
            {
                "datetime": trade_time,
                "symbol": symbol,
                "notional": notional,
                "participation": participation,
                "cost": cost,
                "over_limit": over_limit,
                "missing_bar": missing_bar,
                "date": trade_time.date(),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "datetime",
            "symbol",
            "notional",
            "participation",
            "cost",
            "over_limit",
            "missing_bar",
            "date",
        ],
    )


def _overlay_map(frame: pd.DataFrame | None, value_column: str) -> dict[date, float]:
    if frame is None:
        return {}
    if not {"date", value_column}.issubset(frame.columns):
        raise ValueError(f"{value_column} overlay must contain date and {value_column}")
    dates = [_date_key(value) for value in frame["date"]]
    values = pd.to_numeric(frame[value_column], errors="coerce").to_numpy(dtype=float)
    overlay = pd.DataFrame({"date": dates, "value": values}).dropna(subset=["date"])
    return overlay.groupby("date", sort=False)["value"].sum(min_count=1).to_dict()


def _impact_missing_count(impact: pd.DataFrame | None) -> int:
    if impact is None:
        return 0
    if "cost" not in impact.columns:
        raise ValueError("impact overlay must contain cost")
    return int(impact["cost"].isna().sum())


def _align_overlay_dates(
    overlay: dict[date, float],
    daily_dates: list[date | None],
    name: str,
) -> dict[date, float]:
    available_dates = sorted({day for day in daily_dates if day is not None})
    aligned: dict[date, float] = defaultdict(float)
    beyond_range = []
    for day, value in overlay.items():
        index = bisect_left(available_dates, day)
        if index == len(available_dates):
            if np.isfinite(value) and value != 0:
                beyond_range.append((day, value))
            continue
        aligned[available_dates[index]] += value
    if beyond_range:
        beyond_range.sort(key=lambda item: item[0])
        listed = ", ".join(str(day) for day, _ in beyond_range[:5])
        total = sum(value for _, value in beyond_range)
        raise ValueError(
            f"{name} overlay has non-zero amounts after daily_df ends: "
            f"dates=[{listed}], total={total:g}"
        )
    return dict(aligned)


def apply_costs(
    daily_df: pd.DataFrame | pl.DataFrame,
    *,
    funding: pd.DataFrame | None = None,
    impact: pd.DataFrame | None = None,
) -> pd.DataFrame | pl.DataFrame:
    """Add daily funding and impact overlays without mutating the input."""
    missing_count = _impact_missing_count(impact)
    if missing_count:
        raise ValueError(f"impact has {missing_count} missing cost rows")
    funding_by_date = _overlay_map(funding, "cashflow")
    impact_by_date = _overlay_map(impact, "cost")

    if isinstance(daily_df, pd.DataFrame):
        if "net_pnl" not in daily_df.columns:
            raise ValueError("daily_df must contain net_pnl")
        result = daily_df.copy()
        dates = [_date_key(value) for value in result.index]
        funding_by_date = _align_overlay_dates(funding_by_date, dates, "funding")
        impact_by_date = _align_overlay_dates(impact_by_date, dates, "impact")
        funding_values = [funding_by_date.get(day, 0.0) for day in dates]
        impact_values = [impact_by_date.get(day, 0.0) for day in dates]
        result["funding"] = funding_values
        result["impact"] = impact_values
        result["net_pnl"] = result["net_pnl"] + result["funding"] - result["impact"]
        return result

    if isinstance(daily_df, pl.DataFrame):
        if "date" not in daily_df.columns or "net_pnl" not in daily_df.columns:
            raise ValueError("polars daily_df must contain date and net_pnl")
        dates = [_date_key(value) for value in daily_df["date"].to_list()]
        funding_by_date = _align_overlay_dates(funding_by_date, dates, "funding")
        impact_by_date = _align_overlay_dates(impact_by_date, dates, "impact")
        funding_values = [funding_by_date.get(day, 0.0) for day in dates]
        impact_values = [impact_by_date.get(day, 0.0) for day in dates]
        result = daily_df.with_columns(
            pl.Series("funding", funding_values, dtype=pl.Float64),
            pl.Series("impact", impact_values, dtype=pl.Float64),
        )
        return result.with_columns(
            (pl.col("net_pnl") + pl.col("funding") - pl.col("impact")).alias("net_pnl")
        )

    raise TypeError("daily_df must be a pandas or polars DataFrame")


def cost_sensitivity(
    daily_df: pd.DataFrame | pl.DataFrame,
    *,
    capital: float,
    multipliers: Iterable[float] = (1.0, 2.0, 3.0),
) -> pd.DataFrame:
    """Summarize return and drawdown under cost multipliers; funding and delist costs stay fixed."""
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("capital must be a finite positive number")
    if isinstance(daily_df, pl.DataFrame):
        frame = daily_df.to_pandas()
    elif isinstance(daily_df, pd.DataFrame):
        frame = daily_df.copy()
    else:
        raise TypeError("daily_df must be a pandas or polars DataFrame")
    if "total_pnl" not in frame.columns:
        raise ValueError("daily_df must contain total_pnl")

    total_pnl = pd.to_numeric(frame["total_pnl"], errors="coerce").to_numpy(dtype=float)
    cost = np.zeros(len(frame), dtype=float)
    for column in ("commission", "slippage", "impact"):
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            if column == "impact" and np.isnan(values).any():
                raise ValueError(f"impact has {int(np.isnan(values).sum())} missing cost rows")
            cost += values
    funding = (
        pd.to_numeric(frame["funding"], errors="coerce").to_numpy(dtype=float)
        if "funding" in frame
        else np.zeros(len(frame), dtype=float)
    )
    delist = (
        pd.to_numeric(frame["delist_cost"], errors="coerce").to_numpy(dtype=float)
        if "delist_cost" in frame
        else np.zeros(len(frame), dtype=float)
    )
    if np.isnan(delist).any():
        raise ValueError(
            f"delist_cost has {int(np.isnan(delist).sum())} missing cost rows"
        )

    rows = []
    multiplier_values = tuple(float(value) for value in multipliers)
    for multiplier in multiplier_values:
        net = total_pnl - multiplier * cost + funding - delist
        total_net_pnl = float(np.sum(net))
        total_return = total_net_pnl / capital
        annual_return = total_return * 365 / len(net) if len(net) else 0.0
        daily_returns = net / capital
        standard_deviation = float(np.std(daily_returns, ddof=1)) if len(net) > 1 else 0.0
        sharpe = (
            float(np.mean(daily_returns) / standard_deviation * np.sqrt(365))
            if standard_deviation > 0
            else 0.0
        )
        equity = capital + np.cumsum(net)
        peaks = np.maximum.accumulate(np.r_[capital, equity])[1:]
        drawdowns = equity / peaks - 1 if len(equity) else np.array([])
        max_drawdown = float(np.min(drawdowns) * 100) if len(drawdowns) else 0.0
        rows.append(
            {
                "total_net_pnl": total_net_pnl,
                "total_return": total_return,
                "annual_return": annual_return,
                "sharpe": sharpe,
                "max_drawdown": max_drawdown,
            }
        )
    return pd.DataFrame(
        rows,
        index=pd.Index(multiplier_values, name="multiplier"),
    )
