"""CTA 策略的 vn.py 相容回測引擎。"""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any

from pandas import DataFrame
from vnpy.trader.constant import Direction, Offset, Status
from vnpy.trader.object import OrderData, TradeData
from vnpy_ctastrategy.backtesting import BacktestingEngine as VnpyBacktestingEngine
from vnpy_ctastrategy.base import (
    INTERVAL_DELTA_MAP,
    BacktestingMode,
    StopOrderStatus,
)

from vnpy_nt import _core
from vnpy_nt._time import filter_bars_by_time, utc_sort_key
from vnpy_nt.hypothesis import prepare_engine_hypothesis, set_engine_hypothesis
from vnpy_nt.trials import bind_parameters, log_engine_statistics


def _side(direction: Direction) -> str:
    return "buy" if direction == Direction.LONG else "sell"


class BacktestingEngine(VnpyBacktestingEngine):
    """以 Rust 撮合與逐日 PnL 核心相容 vnpy_ctastrategy。"""

    def __init__(self) -> None:
        super().__init__()
        self._history_is_set = False
        self._full_history: list[Any] = []
        self.lot_size: float | None = None
        self.data_hash: str | None = None

    def set_parameters(self, *args, lot: float | None = None, **kwargs) -> None:
        self.lot_size = lot
        super().set_parameters(*args, **kwargs)
        self._trial_parameters = bind_parameters(
            super().set_parameters,
            args,
            kwargs,
        )
        if lot is not None:
            self._trial_parameters["lot"] = lot

    def add_strategy(self, strategy_class: type, setting: dict) -> None:
        super().add_strategy(strategy_class, setting)
        self._trial_strategy_class = strategy_class
        self._trial_strategy_setting = setting.copy()

    def set_hypothesis(
        self,
        path: str | Path,
        require_commit: bool = True,
    ) -> None:
        set_engine_hypothesis(self, path, require_commit)

    def set_history(self, bars: list[Any]) -> None:
        """直接設定歷史 BarData；呼叫前先 set_parameters 可立即套用日期範圍。"""
        self._full_history = sorted(bars, key=lambda bar: utc_sort_key(bar.datetime))
        self._history_is_set = True
        self._filter_history()

    def send_order(
        self,
        strategy: Any,
        direction: Direction,
        offset: Offset,
        price: float,
        volume: float,
        stop: bool,
        lock: bool,
        net: bool,
    ) -> list[str]:
        if self.pricetick > 0:
            return super().send_order(
                strategy,
                direction,
                offset,
                price,
                volume,
                stop,
                lock,
                net,
            )
        if stop:
            order_id = self.send_stop_order(direction, offset, price, volume)
        else:
            order_id = self.send_limit_order(direction, offset, price, volume)
        return [order_id]

    def load_data(self) -> None:
        if self._history_is_set:
            self._filter_history()
            return
        super().load_data()

    def run_backtesting(self) -> None:
        prepare_engine_hypothesis(self)
        if self._history_is_set:
            self._filter_history()
        super().run_backtesting()

    def _filter_history(self) -> None:
        self.history_data = sorted(
            filter_bars_by_time(
                self._full_history,
                getattr(self, "start", None),
                getattr(self, "end", None),
            ),
            key=lambda bar: utc_sort_key(bar.datetime),
        )

    def load_bar(
        self,
        vt_symbol: str,
        days: int,
        interval,
        callback,
        use_database: bool = True,
    ) -> list:
        if not self._history_is_set:
            return super().load_bar(vt_symbol, days, interval, callback, use_database)
        init_end = self.start - INTERVAL_DELTA_MAP[interval]
        init_start = self.start - timedelta(days=days)
        return [
            bar
            for bar in self._full_history
            if bar.vt_symbol == vt_symbol
            and bar.interval == interval
            and utc_sort_key(init_start)
            <= utc_sort_key(bar.datetime)
            <= utc_sort_key(init_end)
        ]

    def cross_limit_order(self) -> None:
        orders = list(self.active_limit_orders.values())
        if not orders:
            return

        fills = self._match_limit_orders(orders)
        for index, order in enumerate(orders):
            if order.status == Status.SUBMITTING:
                order.status = Status.NOTTRADED
                self.strategy.on_order(order)

            side = _side(order.direction)
            fill = fills.get(index)
            if fill is None:
                continue

            order.traded = order.volume
            order.status = Status.ALLTRADED
            self.strategy.on_order(order)
            self.active_limit_orders.pop(order.vt_orderid, None)

            self.trade_count += 1
            pos_change = order.volume if side == "buy" else -order.volume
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
            self.strategy.pos += pos_change
            self.strategy.on_trade(trade)
            self.trades[trade.vt_tradeid] = trade

    def _match_limit_orders(self, orders: list[OrderData]) -> dict[int, float]:
        fills = {}
        for index, order in enumerate(orders):
            if self.lot_size:
                order.volume = _core.round_quantity(order.volume, self.lot_size)
            if self.mode == BacktestingMode.BAR:
                bar_low = self.bar.low_price
                bar_high = self.bar.high_price
                bar_open = self.bar.open_price
            else:
                bar_open = (
                    self.tick.ask_price_1
                    if order.direction == Direction.LONG
                    else self.tick.bid_price_1
                )
                bar_low = bar_high = bar_open
            fill = _core.match_cta_limit(
                _side(order.direction),
                order.price,
                bar_low,
                bar_high,
                bar_open,
                self.pricetick,
            )
            if fill is not None:
                fills[index] = fill
        return fills

    def cross_stop_order(self) -> None:
        stop_orders = list(self.active_stop_orders.values())
        if not stop_orders:
            return

        fills = self._match_stop_orders(stop_orders)
        for index, stop_order in enumerate(stop_orders):
            side = _side(stop_order.direction)
            fill = fills.get(index)
            if fill is None:
                continue

            self.limit_order_count += 1
            order = OrderData(
                symbol=self.symbol,
                exchange=self.exchange,
                orderid=str(self.limit_order_count),
                direction=stop_order.direction,
                offset=stop_order.offset,
                price=stop_order.price,
                volume=stop_order.volume,
                traded=stop_order.volume,
                status=Status.ALLTRADED,
                gateway_name=self.gateway_name,
                datetime=self.datetime,
            )
            self.limit_orders[order.vt_orderid] = order

            self.trade_count += 1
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
            self.trades[trade.vt_tradeid] = trade
            stop_order.vt_orderids.append(order.vt_orderid)
            stop_order.status = StopOrderStatus.TRIGGERED
            self.active_stop_orders.pop(stop_order.stop_orderid, None)
            self.strategy.on_stop_order(stop_order)
            self.strategy.on_order(order)
            self.strategy.pos += order.volume if side == "buy" else -order.volume
            self.strategy.on_trade(trade)

    def _match_stop_orders(self, stop_orders: list[Any]) -> dict[int, float]:
        fills = {}
        for index, stop_order in enumerate(stop_orders):
            if self.lot_size:
                stop_order.volume = _core.round_quantity(
                    stop_order.volume, self.lot_size
                )
            if self.mode == BacktestingMode.BAR:
                bar_low = self.bar.low_price
                bar_high = self.bar.high_price
                bar_open = self.bar.open_price
            else:
                bar_low = bar_high = bar_open = self.tick.last_price
            fill = _core.match_cta_stop(
                _side(stop_order.direction),
                stop_order.price,
                bar_low,
                bar_high,
                bar_open,
                self.pricetick,
            )
            if fill is not None:
                fills[index] = fill
        return fills

    def calculate_result(self) -> DataFrame:
        self.output("開始計算逐日盯市盈虧")
        for trade in self.trades.values():
            if trade.datetime:
                self.daily_results[trade.datetime.date()].add_trade(trade)

        pre_close = 0.0
        start_pos = 0.0
        for result in self.daily_results.values():
            sides = [_side(trade.direction) for trade in result.trades]
            prices = [trade.price for trade in result.trades]
            volumes = [trade.volume for trade in result.trades]
            holding, trading, commission, slip, end_pos, turnover, net = (
                _core.cta_daily_pnl(
                    result.close_price,
                    pre_close,
                    start_pos,
                    sides,
                    prices,
                    volumes,
                    self.size,
                    self.rate,
                    self.slippage,
                )
            )
            result.pre_close = pre_close or 1.0
            result.start_pos = start_pos
            result.end_pos = end_pos
            result.trade_count = len(result.trades)
            result.turnover = turnover
            result.commission = commission
            result.slippage = slip
            result.holding_pnl = holding
            result.trading_pnl = trading
            result.total_pnl = holding + trading
            result.net_pnl = net
            pre_close = result.close_price
            start_pos = end_pos

        columns: defaultdict[str, list] = defaultdict(list)
        for result in self.daily_results.values():
            for key, value in result.__dict__.items():
                columns[key].append(value)
        if columns:
            self.daily_df = DataFrame.from_dict(columns).set_index("date")
        else:
            self.daily_df = DataFrame()
        self.output("逐日盯市盈虧計算完成")
        return self.daily_df

    def calculate_statistics(
        self,
        df: DataFrame | None = None,
        output: bool = True,
    ) -> dict:
        statistics = super().calculate_statistics(df=df, output=output)
        log_engine_statistics(self, "cta_backtest", statistics)
        return statistics
