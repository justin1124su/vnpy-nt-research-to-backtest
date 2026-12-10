"""Alpha 策略的 vn.py 相容回測引擎。"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl
from vnpy.alpha.strategy.backtesting import BacktestingEngine as VnpyBacktestingEngine
from vnpy.alpha.strategy.template import AlphaStrategy
from vnpy.trader.constant import Direction, Offset, Status
from vnpy.trader.object import OrderData, TradeData
from vnpy.trader.utility import extract_vt_symbol

from vnpy_nt import _core
from vnpy_nt._time import filter_bars_by_time, utc_sort_key
from vnpy_nt.hypothesis import prepare_engine_hypothesis, set_engine_hypothesis
from vnpy_nt.trials import bind_parameters, log_engine_statistics


def _side(direction: Direction) -> str:
    return "buy" if direction == Direction.LONG else "sell"


class BacktestingEngine(VnpyBacktestingEngine):
    """以 Rust 撮合與逐日 PnL 核心相容 vnpy.alpha。"""

    def __init__(
        self,
        lab,
        price_limit: float | None = None,
        delist_penalty: float = 0.0,
        unsealed_last_bars: dict[str, datetime] | None = None,
    ) -> None:
        if not math.isfinite(delist_penalty) or delist_penalty < 0:
            raise ValueError("delist_penalty must be finite and >= 0")
        super().__init__(lab)
        self.lot_sizes: dict[str, float] = {}
        self.price_limit = price_limit
        self.delist_penalty = delist_penalty
        self.unsealed_last_bars = unsealed_last_bars or {}
        self._history_is_set = False
        self.data_hash: str | None = None
        self._supplied_last_bars: dict[str, datetime] = {}
        self.delist_times: dict[str, datetime] = {}
        self.delist_paid = 0.0
        self.delist_costs: defaultdict[date, float] = defaultdict(float)
        self.delisted: dict[str, datetime] = {}

    def set_parameters(self, *args: Any, **kwargs: Any) -> None:
        super().set_parameters(*args, **kwargs)
        self._trial_parameters = bind_parameters(
            super().set_parameters,
            args,
            kwargs,
        )

    def add_strategy(
        self,
        strategy_class: type,
        setting: dict,
        signal_df: pl.DataFrame,
    ) -> None:
        super().add_strategy(strategy_class, setting, signal_df)
        self._trial_strategy_class = strategy_class
        self._trial_strategy_setting = setting.copy()

    def set_hypothesis(
        self,
        path: str | Path,
        require_commit: bool = True,
    ) -> None:
        set_engine_hypothesis(self, path, require_commit)

    def set_history(self, bars: list) -> None:
        """直接設定歷史 BarData；呼叫前先 set_parameters 可立即套用日期範圍。"""
        self._supplied_last_bars = {}
        for bar in bars:
            last_bar = self._supplied_last_bars.get(bar.vt_symbol)
            if last_bar is None or utc_sort_key(bar.datetime) > utc_sort_key(last_bar):
                self._supplied_last_bars[bar.vt_symbol] = bar.datetime
        self._history_is_set = True
        self._set_history(bars)

    def _set_history(self, bars: list) -> None:
        self.history_data.clear()
        self.dts.clear()
        filtered_bars = filter_bars_by_time(
            bars,
            getattr(self, "start", None),
            getattr(self, "end", None),
        )
        for bar in filtered_bars:
            self.history_data[(bar.datetime, bar.vt_symbol)] = bar
            self.dts.add(bar.datetime)
        self._build_delist_schedule()

    def _build_delist_schedule(self) -> None:
        self.delist_times = {}
        self.delist_paid = 0.0
        self.delist_costs = defaultdict(float)
        self.delisted = {}
        if not self.dts:
            return
        window_end = max(self.dts, key=utc_sort_key)
        last_bars: dict[str, datetime] = {}
        for bar in self.history_data.values():
            last_bar = last_bars.get(bar.vt_symbol)
            if last_bar is None or utc_sort_key(bar.datetime) > utc_sort_key(last_bar):
                last_bars[bar.vt_symbol] = bar.datetime
        for vt_symbol, last_bar in last_bars.items():
            unsealed_last = self.unsealed_last_bars.get(
                vt_symbol,
                self._supplied_last_bars.get(vt_symbol, last_bar),
            )
            if (
                utc_sort_key(last_bar) < utc_sort_key(window_end)
                and utc_sort_key(unsealed_last) < utc_sort_key(window_end)
            ):
                self.delist_times[vt_symbol] = last_bar

    def load_data(self) -> None:
        if not self._history_is_set:
            super().load_data()
            self._build_delist_schedule()
            return
        self._set_history(list(self.history_data.values()))

    def run_backtesting(self) -> None:
        prepare_engine_hypothesis(self)
        if self._history_is_set:
            self._set_history(list(self.history_data.values()))
        super().run_backtesting()

    def send_order(
        self,
        strategy: AlphaStrategy,
        vt_symbol: str,
        direction: Direction,
        offset: Offset,
        price: float,
        volume: float,
    ) -> list[str]:
        if self.priceticks[vt_symbol] > 0:
            return super().send_order(
                strategy,
                vt_symbol,
                direction,
                offset,
                price,
                volume,
            )
        symbol, exchange = extract_vt_symbol(vt_symbol)
        self.limit_order_count += 1
        order = OrderData(
            symbol=symbol,
            exchange=exchange,
            orderid=str(self.limit_order_count),
            direction=direction,
            offset=offset,
            price=price,
            volume=volume,
            status=Status.SUBMITTING,
            datetime=self.datetime,
            gateway_name=self.gateway_name,
        )
        self.active_limit_orders[order.vt_orderid] = order
        self.limit_orders[order.vt_orderid] = order
        return [order.vt_orderid]

    def cross_order(self) -> None:
        for order in list(self.active_limit_orders.values()):
            if (self.datetime, order.vt_symbol) not in self.history_data:
                continue
            bar = self.bars[order.vt_symbol]
            side = _side(order.direction)
            tick = self.priceticks[order.vt_symbol]
            previous_close = self.pre_closes.get(order.vt_symbol, 0.0)
            if order.status == Status.SUBMITTING:
                order.status = Status.NOTTRADED
                self.strategy.update_order(order)
            lot = self.lot_sizes.get(order.vt_symbol)
            if lot:
                order.volume = _core.round_quantity(order.volume, lot)
            fill = _core.match_alpha_limit(
                side,
                order.price,
                bar.low_price,
                bar.high_price,
                bar.open_price,
                previous_close,
                tick,
                self.price_limit,
            )
            if fill is None:
                continue

            order.traded = order.volume
            order.status = Status.ALLTRADED
            self.strategy.update_order(order)
            self.active_limit_orders.pop(order.vt_orderid, None)

            self.trade_count += 1
            if self.fill_price == "vwap":
                fill = self.get_bar_vwap(bar)
            trade = TradeData(
                symbol=order.symbol,
                exchange=order.exchange,
                orderid=order.orderid,
                tradeid=str(self.trade_count),
                direction=order.direction,
                offset=order.offset,
                price=fill,
                volume=order.volume,
                datetime=self.datetime,
                gateway_name=self.gateway_name,
            )
            size = self.sizes[trade.vt_symbol]
            trade_turnover = trade.price * trade.volume * size
            rate = (
                self.long_rates[trade.vt_symbol]
                if trade.direction == Direction.LONG
                else self.short_rates[trade.vt_symbol]
            )
            if trade.direction == Direction.LONG:
                self.cash -= trade_turnover
            else:
                self.cash += trade_turnover
            self.cash -= trade_turnover * rate
            self.strategy.update_trade(trade)
            self.trades[trade.vt_tradeid] = trade
        for vt_symbol, delist_time in self.delist_times.items():
            if (
                self.datetime is None
                or utc_sort_key(self.datetime) != utc_sort_key(delist_time)
            ):
                continue
            position = self.strategy.pos_data.get(vt_symbol, 0.0)
            if not position or self.delist_penalty <= 0:
                continue
            bar = self.bars[vt_symbol]
            lost = (
                abs(position)
                * bar.close_price
                * self.sizes[vt_symbol]
                * self.delist_penalty
            )
            self.cash -= lost
            self.delist_costs[self.datetime.date()] += lost
            self.delist_paid += lost
            self.delisted[vt_symbol] = self.datetime

    def calculate_result(self) -> pl.DataFrame | None:
        if not self.trades:
            return None
        for trade in self.trades.values():
            if trade.datetime:
                self.daily_results[trade.datetime.date()].add_trade(trade)

        pre_closes: dict[str, float] = {}
        start_poses: dict[str, float] = {}
        for daily in self.daily_results.values():
            daily.pre_closes = pre_closes
            daily.start_poses = start_poses
            daily.trade_count = 0
            daily.turnover = 0.0
            daily.commission = 0.0
            daily.trading_pnl = 0.0
            daily.holding_pnl = 0.0
            daily.total_pnl = 0.0
            daily.net_pnl = 0.0
            daily.end_poses = {}
            for vt_symbol, contract in daily.contract_results.items():
                trades = contract.trades
                holding, trading, commission, end_pos, turnover, net = (
                    _core.alpha_contract_pnl(
                        contract.close_price,
                        pre_closes.get(vt_symbol, 0.0),
                        start_poses.get(vt_symbol, 0.0),
                        self.sizes[vt_symbol],
                        self.long_rates[vt_symbol],
                        self.short_rates[vt_symbol],
                        [_side(trade.direction) for trade in trades],
                        [trade.price for trade in trades],
                        [trade.volume for trade in trades],
                    )
                )
                contract.pre_close = pre_closes.get(vt_symbol, 0.0)
                contract.start_pos = start_poses.get(vt_symbol, 0.0)
                contract.end_pos = end_pos
                contract.trade_count = len(trades)
                contract.turnover = turnover
                contract.commission = commission
                contract.holding_pnl = holding
                contract.trading_pnl = trading
                contract.total_pnl = holding + trading
                contract.net_pnl = net
                daily.trade_count += contract.trade_count
                daily.turnover += turnover
                daily.commission += commission
                daily.holding_pnl += holding
                daily.trading_pnl += trading
                daily.total_pnl += holding + trading
                daily.net_pnl += net
                daily.end_poses[vt_symbol] = end_pos
            delist_cost = self.delist_costs.get(daily.date, 0.0)
            daily.net_pnl -= delist_cost
            pre_closes = daily.close_prices
            start_poses = daily.end_poses

        results: defaultdict[str, list] = defaultdict(list)
        fields = (
            "date",
            "trade_count",
            "turnover",
            "commission",
            "trading_pnl",
            "holding_pnl",
            "total_pnl",
            "net_pnl",
        )
        for daily in self.daily_results.values():
            for field in fields:
                results[field].append(getattr(daily, field))
            results["delist_cost"].append(self.delist_costs.get(daily.date, 0.0))
        self.daily_df = pl.DataFrame(
            [
                pl.Series("date", results["date"], dtype=pl.Date),
                pl.Series("trade_count", results["trade_count"], dtype=pl.Int64),
                *[
                    pl.Series(field, results[field], dtype=pl.Float64)
                    for field in fields[2:]
                ],
                pl.Series("delist_cost", results["delist_cost"], dtype=pl.Float64),
            ]
        )
        return self.daily_df

    def calculate_statistics(self) -> dict:
        statistics = super().calculate_statistics()
        log_engine_statistics(self, "alpha_backtest", statistics)
        return statistics
