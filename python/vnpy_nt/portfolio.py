"""以逐筆成交 replay 方式合併 CTA 與 alpha sleeves。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from vnpy.trader.constant import Interval

from vnpy_nt import _core
from vnpy_nt._time import filter_bars_by_time
from vnpy_nt.alpha import BacktestingEngine as AlphaBacktestingEngine
from vnpy_nt.costs import (
    _align_overlay_dates,
    funding_cashflows,
    impact_costs,
)
from vnpy_nt.cta import BacktestingEngine as CtaBacktestingEngine
from vnpy_nt.trials import input_data_hash, log_trial_if_configured


@dataclass
class Sleeve:
    name: str
    kind: Literal["cta", "alpha"]
    strategy_class: type
    setting: dict[str, Any]
    symbols: list[str]
    base_capital: float
    engine_parameters: dict[str, Any] = field(default_factory=dict)
    hypothesis: str | Path | None = None


@dataclass
class SleeveResult:
    trades: pd.DataFrame
    daily_pnl: pd.Series
    daily_positions: pd.DataFrame
    daily_funding: pd.Series | None = None
    daily_impact: pd.Series | None = None
    daily_delist: pd.Series | None = None


def _interval_from_bars(bars: list[Any]) -> str:
    aliases = {
        "1m": "1m",
        "minute": "1m",
        "1h": "1h",
        "hour": "1h",
        "1d": "1d",
        "daily": "1d",
    }
    intervals = set()
    for bar in bars:
        value = getattr(bar, "interval", None)
        key = getattr(value, "name", str(value)).lower()
        if key not in aliases:
            raise ValueError(f"unsupported bar interval for cost overlay: {value}")
        intervals.add(aliases[key])
    if len(intervals) != 1:
        raise ValueError("cost overlays require bars with one common interval")
    return intervals.pop()


class PortfolioAllocator:
    """用 sleeve 歷史成交與逐日 PnL 進行資金權重 replay。"""

    def __init__(
        self,
        sleeves: list[Sleeve],
        weight_method: str | dict[str, float] = "equal",
        schedule: Literal["D", "W", "M"] | None = "M",
        lookback: int = 20,
        drift_threshold: float | None = None,
        rate: float = 0.0005,
        slippage: float = 0.0,
        size: float = 1.0,
        funding: pd.DataFrame | None = None,
        impact_coef: float | None = None,
        impact_exponent: float = 0.5,
    ) -> None:
        if not sleeves or any(sleeve.base_capital <= 0 for sleeve in sleeves):
            raise ValueError("至少需要一個 base_capital 為正的 sleeve")
        if schedule not in {None, "D", "W", "M"}:
            raise ValueError("schedule 必須是 D、W、M 或 None")
        if lookback <= 1 or (drift_threshold is not None and drift_threshold < 0):
            raise ValueError("lookback 必須大於 1，drift_threshold 不可為負數")
        self.sleeves = sleeves
        self.weight_method = weight_method
        self.schedule = schedule
        self.lookback = lookback
        self.drift_threshold = drift_threshold
        self.rate = rate
        self.slippage = slippage
        self.size = size
        self.funding = funding
        self.impact_coef = impact_coef
        self.impact_exponent = impact_exponent
        self.sleeve_results: dict[str, SleeveResult] = {}
        self._sleeve_hypotheses: dict[str, str] = {}

    def run(
        self,
        bars: list[Any],
        *,
        data_hash: str | None = None,
        trials_log: str | Path | None = None,
    ) -> pd.DataFrame:
        """先以 base capital 執行各 sleeve，再進行組合 replay。

        Funding 與 impact 在 sleeve 層計算，因為 replay 會線性縮放其 daily PnL。
        """
        self._sleeve_hypotheses = {}
        by_symbol: dict[str, list[Any]] = {}
        for bar in bars:
            by_symbol.setdefault(bar.vt_symbol, []).append(bar)
        results = {
            sleeve.name: self._run_sleeve(sleeve, by_symbol)
            for sleeve in self.sleeves
        }
        output = self.replay(results, bars)
        final_equity = (
            float(output["equity"].iloc[-1])
            if not output.empty
            else float(sum(sleeve.base_capital for sleeve in self.sleeves))
        )
        total_costs = float(output["cost"].sum()) if "cost" in output else 0.0
        sleeve_hypotheses = dict(self._sleeve_hypotheses)
        hypothesis_hash = (
            hashlib.sha256(
                json.dumps(sleeve_hypotheses, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if sleeve_hypotheses
            else None
        )
        log_trial_if_configured(
            trials_log,
            kind="portfolio",
            params={
                "weight_method": self.weight_method,
                "schedule": self.schedule,
                "lookback": self.lookback,
                "drift_threshold": self.drift_threshold,
                "rate": self.rate,
                "slippage": self.slippage,
                "size": self.size,
                "impact_coef": getattr(self, "impact_coef", None),
                "impact_exponent": getattr(self, "impact_exponent", 0.5),
                "funding_rows": (
                    len(self.funding)
                    if getattr(self, "funding", None) is not None
                    else 0
                ),
                "sleeve_hypotheses": sleeve_hypotheses,
                "sleeves": [
                    {
                        "name": sleeve.name,
                        "kind": sleeve.kind,
                        "strategy_class": (
                            f"{sleeve.strategy_class.__module__}."
                            f"{sleeve.strategy_class.__qualname__}"
                        ),
                        "setting": sleeve.setting,
                        "symbols": sleeve.symbols,
                        "base_capital": sleeve.base_capital,
                        "engine_parameters": sleeve.engine_parameters,
                    }
                    for sleeve in self.sleeves
                ],
            },
            metrics={
                "final_equity": final_equity,
                "total_costs": total_costs,
            },
            data_hash=(
                data_hash if data_hash is not None else input_data_hash(bars)
            ),
            hypothesis_hash=hypothesis_hash,
        )
        return output

    def replay(
        self,
        sleeve_results: dict[str, SleeveResult],
        bars: list[Any],
    ) -> pd.DataFrame:
        """對已完成的 sleeve 回測結果執行每日權重與成交 replay。"""
        self.sleeve_results = sleeve_results
        daily_dates = sorted(
            {
                pd.Timestamp(day).date()
                for result in sleeve_results.values()
                for day in result.daily_pnl.index
            }
        )
        if not daily_dates:
            return pd.DataFrame()
        daily_pnl = np.zeros((len(daily_dates), len(self.sleeves)), dtype=float)
        base_capitals = np.asarray([sleeve.base_capital for sleeve in self.sleeves])
        for sleeve_index, sleeve in enumerate(self.sleeves):
            values = sleeve_results[sleeve.name].daily_pnl
            by_day = {
                pd.Timestamp(day).date(): float(value)
                for day, value in values.items()
            }
            daily_pnl[:, sleeve_index] = [by_day.get(day, 0.0) for day in daily_dates]
        daily_funding = np.zeros_like(daily_pnl)
        daily_impact = np.zeros_like(daily_pnl)
        daily_delist = np.zeros_like(daily_pnl)
        has_cost_overlay = False
        for sleeve_index, sleeve in enumerate(self.sleeves):
            result = sleeve_results[sleeve.name]
            for series, destination, name in (
                (result.daily_funding, daily_funding, "funding"),
                (result.daily_impact, daily_impact, "impact"),
                (result.daily_delist, daily_delist, "delist"),
            ):
                if series is None:
                    continue
                has_cost_overlay = True
                by_day = {
                    pd.Timestamp(day).date(): float(value)
                    for day, value in series.items()
                }
                aligned = _align_overlay_dates(by_day, daily_dates, name)
                destination[:, sleeve_index] = [
                    aligned.get(day, 0.0) for day in daily_dates
                ]
        daily_overlay = (daily_funding - daily_impact - daily_delist).reshape(-1).tolist()
        returns = (daily_pnl + daily_funding - daily_impact - daily_delist) / base_capitals
        target_weights = self._target_weights(returns)
        schedule_flags = self._schedule_flags(daily_dates)
        day_indexes = {day: index for index, day in enumerate(daily_dates)}
        trade_frames = []
        symbols = {bar.vt_symbol for bar in bars}
        for sleeve_index, sleeve in enumerate(self.sleeves):
            trades = sleeve_results[sleeve.name].trades
            if trades.empty:
                continue
            frame = trades[["datetime", "vt_symbol", "signed_qty", "price"]].copy()
            frame["day_idx"] = frame["datetime"].map(
                lambda value: pd.Timestamp(value).date()
            ).map(day_indexes)
            frame["vt_symbol"] = frame["vt_symbol"].astype(str)
            symbols.update(frame["vt_symbol"].unique())
            frame["sleeve_idx"] = sleeve_index
            frame["timestamp_ns"] = (
                pd.to_datetime(frame["datetime"], utc=True)
                .dt.as_unit("ns")
                .astype("int64")
            )
            trade_frames.append(frame)
        ordered_symbols = sorted(symbols)
        if not ordered_symbols:
            ordered_symbols = ["__empty__"]
        symbol_indexes = {symbol: index for index, symbol in enumerate(ordered_symbols)}

        if trade_frames:
            flat_trades = pd.concat(trade_frames, ignore_index=True)
            if flat_trades["day_idx"].isna().any():
                raise ValueError("sleeve trade date is missing from daily PnL dates")
            flat_trades["symbol_idx"] = flat_trades["vt_symbol"].map(symbol_indexes)
            if flat_trades["symbol_idx"].isna().any():
                raise ValueError("sleeve trade symbol is missing from replay symbols")
            flat_trades = flat_trades.sort_values(
                ["day_idx", "timestamp_ns", "symbol_idx", "sleeve_idx"],
                kind="stable",
            )
            trade_days = flat_trades["day_idx"].to_numpy(dtype=np.int64).tolist()
            trade_timestamps = flat_trades["timestamp_ns"].to_numpy(dtype=np.int64).tolist()
            trade_symbols = flat_trades["symbol_idx"].to_numpy(dtype=np.int64).tolist()
            trade_sleeves = flat_trades["sleeve_idx"].to_numpy(dtype=np.int64).tolist()
            trade_quantities = flat_trades["signed_qty"].to_numpy(dtype=float).tolist()
            trade_prices = flat_trades["price"].to_numpy(dtype=float).tolist()
        else:
            trade_days = []
            trade_timestamps = []
            trade_symbols = []
            trade_sleeves = []
            trade_quantities = []
            trade_prices = []

        daily_opens = np.full(
            (len(daily_dates), len(ordered_symbols)), np.nan, dtype=float
        )
        daily_closes = np.full_like(daily_opens, np.nan)
        daily_open_timestamps = np.full(
            (len(daily_dates), len(ordered_symbols)), -1, dtype=np.int64
        )
        bar_frame = self._daily_bar_frame(bars, daily_dates)
        if not bar_frame.empty:
            date_indices = bar_frame["date"].map(day_indexes)
            symbol_indices = bar_frame["vt_symbol"].map(symbol_indexes)
            valid = date_indices.notna() & symbol_indices.notna()
            valid_rows = np.flatnonzero(valid.to_numpy())
            day_indexes_array = date_indices.iloc[valid_rows].to_numpy(dtype=np.int64)
            symbol_indexes_array = symbol_indices.iloc[valid_rows].to_numpy(
                dtype=np.int64
            )
            daily_opens[day_indexes_array, symbol_indexes_array] = (
                bar_frame["open"].to_numpy(dtype=float)[valid_rows]
            )
            daily_closes[day_indexes_array, symbol_indexes_array] = (
                bar_frame["close"].to_numpy(dtype=float)[valid_rows]
            )
            daily_open_timestamps[day_indexes_array, symbol_indexes_array] = (
                bar_frame["open_timestamp"].to_numpy(dtype=np.int64)[valid_rows]
            )

        replayed = _core.replay_portfolio(
            trade_days,
            trade_timestamps,
            trade_symbols,
            trade_sleeves,
            trade_quantities,
            trade_prices,
            daily_pnl.reshape(-1).tolist(),
            target_weights.reshape(-1).tolist(),
            base_capitals.tolist(),
            daily_opens.reshape(-1).tolist(),
            daily_open_timestamps.reshape(-1).tolist(),
            daily_closes.reshape(-1).tolist(),
            len(daily_dates),
            len(self.sleeves),
            len(ordered_symbols),
            schedule_flags,
            self.drift_threshold,
            self.rate,
            self.slippage,
            self.size,
            daily_overlay,
        )
        (
            net_pnl,
            costs,
            turnover,
            equity,
            deferred_rebalance_qty,
            rebalanced,
            scales,
            actual_weights,
            contributions,
        ) = replayed
        scales = np.asarray(scales).reshape((len(daily_dates), len(self.sleeves)))
        actual_weights = np.asarray(actual_weights).reshape(
            (len(daily_dates), len(self.sleeves))
        )
        contributions = np.asarray(contributions).reshape(
            (len(daily_dates), len(self.sleeves))
        )
        overlay_funding = (scales * daily_funding).sum(axis=1)
        overlay_impact = (scales * daily_impact).sum(axis=1)
        overlay_delist = (scales * daily_delist).sum(axis=1)
        if has_cost_overlay:
            costs = np.asarray(costs, dtype=float) + overlay_impact + overlay_delist
        output = pd.DataFrame(
            {
                "net_pnl": net_pnl,
                "cost": costs,
                "turnover": turnover,
                "rebalanced": rebalanced,
                "equity": equity,
                "deferred_rebalance_qty": deferred_rebalance_qty,
            },
            index=pd.Index(daily_dates, name="date"),
        )
        if has_cost_overlay:
            output["funding"] = overlay_funding
            output["impact"] = overlay_impact
            output["delist"] = overlay_delist
        for sleeve_index, sleeve in enumerate(self.sleeves):
            output[f"{sleeve.name}_target_weight"] = target_weights[:, sleeve_index]
            output[f"{sleeve.name}_actual_weight"] = actual_weights[:, sleeve_index]
            output[f"{sleeve.name}_scale"] = scales[:, sleeve_index]
            output[f"{sleeve.name}_contribution"] = contributions[:, sleeve_index]
        return output

    def _target_weights(self, returns: np.ndarray) -> np.ndarray:
        n_days, n_sleeves = returns.shape
        weights = np.zeros((n_days, n_sleeves), dtype=float)
        equal = np.full(n_sleeves, 1.0 / n_sleeves)
        if isinstance(self.weight_method, dict):
            fixed = np.asarray(
                [self.weight_method.get(sleeve.name, 0.0) for sleeve in self.sleeves]
            )
            total = fixed.sum()
            if total <= 0:
                raise ValueError("fixed 權重總和必須為正數")
            weights[:] = fixed / total
            return weights
        if self.weight_method == "equal":
            weights[:] = equal
            return weights
        if self.weight_method not in {"inverse_vol", "risk_parity"}:
            raise ValueError("weight_method 必須是 fixed dict、equal、inverse_vol 或 risk_parity")
        for day in range(n_days):
            if day < self.lookback:
                weights[day] = equal
                continue
            window = returns[day - self.lookback : day]
            if not np.isfinite(window).all():
                weights[day] = equal
                continue
            covariance = np.cov(window, rowvar=False, ddof=1)
            covariance = np.atleast_2d(covariance)
            if self.weight_method == "inverse_vol":
                volatility = np.sqrt(np.maximum(np.diag(covariance), 0.0))
                inverse = np.divide(
                    1.0,
                    volatility,
                    out=np.zeros_like(volatility),
                    where=volatility > 0,
                )
                weights[day] = inverse / inverse.sum() if inverse.sum() else equal
            else:
                weights[day] = self._risk_parity(covariance, equal)
        return weights

    @staticmethod
    def _risk_parity(covariance: np.ndarray, equal: np.ndarray) -> np.ndarray:
        n_sleeves = len(equal)
        if not np.isfinite(covariance).all():
            return equal.copy()
        mean_variance = float(np.mean(np.diag(covariance)))
        if mean_variance > 0:
            covariance = covariance / mean_variance
        elif np.allclose(covariance, 0):
            return equal.copy()

        def objective(values: np.ndarray) -> float:
            portfolio_vol = np.sqrt(max(values @ covariance @ values, 1e-20))
            risk = values * (covariance @ values) / portfolio_vol
            return float(np.square(risk - portfolio_vol / n_sleeves).sum())

        fit = minimize(
            objective,
            equal.copy(),
            method="SLSQP",
            bounds=[(1e-8, 1.0)] * n_sleeves,
            constraints=[{"type": "eq", "fun": lambda values: values.sum() - 1.0}],
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if not fit.success or fit.x.sum() <= 0:
            return equal.copy()
        return fit.x / fit.x.sum()

    def _schedule_flags(self, dates: list[date]) -> list[bool]:
        if self.schedule is None:
            return [False] * len(dates)
        flags: list[bool] = []
        previous_key = None
        for day in dates:
            if self.schedule == "D":
                key = day
            elif self.schedule == "W":
                iso = day.isocalendar()
                key = (iso.year, iso.week)
            else:
                key = (day.year, day.month)
            flags.append(key != previous_key)
            previous_key = key
        return flags

    @staticmethod
    def _daily_bar_frame(bars: list[Any], dates: list[date]) -> pd.DataFrame:
        rows = [
            {
                "datetime": bar.datetime,
                "date": bar.datetime.date(),
                "vt_symbol": bar.vt_symbol,
                "open": bar.open_price,
                "close": bar.close_price,
            }
            for bar in bars
        ]
        if not rows:
            return pd.DataFrame(
                columns=["date", "vt_symbol", "open", "open_timestamp", "close"]
            )
        frame = pd.DataFrame(rows).sort_values(
            ["date", "vt_symbol", "datetime"], kind="stable"
        )
        frame = frame.loc[frame["date"].isin(dates)]
        grouping = frame.groupby(["date", "vt_symbol"], sort=True, observed=True)
        opens = grouping.head(1)[
            ["date", "vt_symbol", "open", "datetime"]
        ].rename(columns={"datetime": "open_timestamp"})
        opens["open_timestamp"] = (
            pd.to_datetime(opens["open_timestamp"], utc=True)
            .dt.as_unit("ns")
            .astype("int64")
        )
        closes = grouping.tail(1)[["date", "vt_symbol", "close"]]
        return opens.merge(
            closes,
            on=["date", "vt_symbol"],
            how="inner",
            validate="one_to_one",
        )

    def _run_sleeve(
        self,
        sleeve: Sleeve,
        by_symbol: dict[str, list[Any]],
    ) -> SleeveResult:
        symbols = sleeve.symbols
        bars = sorted(
            (bar for symbol in symbols for bar in by_symbol.get(symbol, [])),
            key=lambda bar: (bar.datetime, bar.vt_symbol),
        )
        if not bars:
            raise ValueError(f"{sleeve.name} 沒有歷史資料")
        settings = dict(sleeve.engine_parameters)
        daily_delist = None
        if sleeve.kind == "cta":
            size = settings.get("size", self.size)
            self._validate_contract_size(sleeve, size)
            trade_frames = []
            pnl_series = []
            funding_series = []
            impact_series = []
            for symbol in symbols:
                symbol_bars = by_symbol.get(symbol, [])
                if not symbol_bars:
                    continue
                engine = CtaBacktestingEngine()
                if sleeve.hypothesis is not None:
                    engine.set_hypothesis(sleeve.hypothesis)
                engine_start = settings.get("start", symbol_bars[0].datetime)
                engine_end = settings.get("end", symbol_bars[-1].datetime)
                engine.set_parameters(
                    vt_symbol=symbol,
                    interval=settings.get(
                        "interval", symbol_bars[0].interval or Interval.MINUTE
                    ),
                    start=engine_start,
                    end=engine_end,
                    rate=settings.get("rate", self.rate),
                    slippage=settings.get("slippage", self.slippage),
                    size=size,
                    pricetick=settings.get("pricetick", 0),
                    lot=settings.get("lot"),
                    capital=int(sleeve.base_capital / len(symbols)),
                )
                engine.add_strategy(sleeve.strategy_class, sleeve.setting)
                engine.set_history(symbol_bars)
                engine.run_backtesting()
                self._remember_sleeve_hypothesis(sleeve, engine)
                daily = engine.calculate_result()
                daily, daily_funding, daily_impact = self._apply_cost_overlays(
                    daily,
                    engine,
                    filter_bars_by_time(symbol_bars, engine_start, engine_end),
                    size,
                )
                if not daily.empty and "net_pnl" in daily.columns:
                    pnl_series.append(daily["net_pnl"])
                    if daily_funding is not None:
                        funding_series.append(daily_funding)
                    if daily_impact is not None:
                        impact_series.append(daily_impact)
                trade_frames.append(self._trade_frame(engine.trades.values()))
            trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
            daily_pnl = (
                pd.concat(pnl_series).groupby(level=0).sum()
                if pnl_series
                else pd.Series(dtype=float, name="net_pnl")
            )
            positions = pd.DataFrame()
            daily_funding = (
                pd.concat(funding_series).groupby(level=0).sum() if funding_series else None
            )
            daily_impact = (
                pd.concat(impact_series).groupby(level=0).sum() if impact_series else None
            )
        elif sleeve.kind == "alpha":
            lab = settings.pop("lab")
            signal_df = settings.pop("signal_df")
            engine = AlphaBacktestingEngine(
                lab,
                delist_penalty=settings.get("delist_penalty", 0.0),
                unsealed_last_bars=settings.get("unsealed_last_bars"),
            )
            if sleeve.hypothesis is not None:
                engine.set_hypothesis(sleeve.hypothesis)
            engine.lot_sizes = settings.get("lot_sizes", {})
            engine_start = settings.get("start", bars[0].datetime)
            engine_end = settings.get("end", bars[-1].datetime)
            engine.set_parameters(
                vt_symbols=symbols,
                interval=settings.get("interval", bars[0].interval or Interval.MINUTE),
                start=engine_start,
                end=engine_end,
                capital=int(sleeve.base_capital),
            )
            for size in engine.sizes.values():
                self._validate_contract_size(sleeve, size)
            engine.add_strategy(sleeve.strategy_class, sleeve.setting, signal_df)
            engine.set_history(bars)
            engine.run_backtesting()
            self._remember_sleeve_hypothesis(sleeve, engine)
            daily = engine.calculate_result()
            if daily is not None:
                daily, daily_funding, daily_impact = self._apply_cost_overlays(
                    daily,
                    engine,
                    filter_bars_by_time(bars, engine_start, engine_end),
                    engine.sizes,
                )
                if "delist_cost" in daily.columns:
                    daily_delist = pd.Series(
                        daily["delist_cost"].to_list(),
                        index=daily["date"].to_list(),
                    )
            else:
                daily_funding = None
                daily_impact = None
            trades = self._trade_frame(engine.trades.values())
            positions = pd.DataFrame()
            if daily is not None and "net_pnl" in daily.columns:
                net_pnl = daily["net_pnl"]
                if "delist_cost" in daily.columns:
                    net_pnl = net_pnl + daily["delist_cost"]
                daily_pnl = pd.Series(
                    net_pnl.to_list(),
                    index=daily["date"].to_list(),
                )
            else:
                daily_pnl = pd.Series(dtype=float, name="net_pnl")
        else:
            raise ValueError(f"未知 sleeve kind：{sleeve.kind}")
        return SleeveResult(
            trades,
            daily_pnl,
            positions,
            daily_funding,
            daily_impact,
            daily_delist,
        )

    def _apply_cost_overlays(
        self,
        daily: Any,
        engine: Any,
        bars: list[Any],
        sizes: float | dict[str, float],
    ) -> tuple[Any, pd.Series | None, pd.Series | None]:
        if self.funding is None and self.impact_coef is None:
            return daily, None, None
        if daily is None:
            return daily, None, None
        is_empty = daily.empty if isinstance(daily, pd.DataFrame) else daily.is_empty()
        if is_empty or "net_pnl" not in daily.columns:
            return daily, None, None
        interval = _interval_from_bars(bars)
        funding_rows = (
            funding_cashflows(
                engine.trades.values(),
                self.funding,
                bars,
                sizes=sizes,
                interval=interval,
            )
            if self.funding is not None
            else None
        )
        impact_rows = (
            impact_costs(
                engine.trades.values(),
                bars,
                sizes=sizes,
                coef=self.impact_coef,
                exponent=self.impact_exponent,
                interval=interval,
            )
            if self.impact_coef is not None
            else None
        )
        if impact_rows is not None:
            missing_count = int(impact_rows["cost"].isna().sum())
            if missing_count:
                raise ValueError(f"impact has {missing_count} missing cost rows")

        def daily_overlay(frame: pd.DataFrame | None, value_column: str):
            if frame is None:
                return None
            if frame.empty:
                return pd.Series(dtype=float)
            return frame.groupby("date", sort=False)[value_column].sum(min_count=1)

        return (
            daily,
            daily_overlay(funding_rows, "cashflow"),
            daily_overlay(impact_rows, "cost"),
        )

    def _remember_sleeve_hypothesis(self, sleeve: Sleeve, engine: Any) -> None:
        hypothesis_hash = getattr(engine, "_trial_hypothesis_hash", None)
        if hypothesis_hash is not None:
            self._sleeve_hypotheses.setdefault(sleeve.name, hypothesis_hash)

    def _validate_contract_size(self, sleeve: Sleeve, size: float) -> None:
        if size != self.size:
            raise ValueError(
                "PortfolioAllocator v1 只支援所有 sleeve 共用同一個 contract size "
                f"(allocator size={self.size}, {sleeve.name} size={size})"
            )

    @staticmethod
    def _trade_frame(trades: Any) -> pd.DataFrame:
        rows = [
            {
                "datetime": trade.datetime,
                "vt_symbol": trade.vt_symbol,
                "signed_qty": (
                    float(trade.volume)
                    if trade.direction.name == "LONG"
                    else -float(trade.volume)
                ),
                "price": float(trade.price),
            }
            for trade in trades
        ]
        return pd.DataFrame(
            rows, columns=["datetime", "vt_symbol", "signed_qty", "price"]
        )
