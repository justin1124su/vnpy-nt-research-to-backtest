"""Crypto cross-sectional long-short strategy for the vnpy-nt e2e run."""

from __future__ import annotations

import polars as pl
from vnpy.alpha import AlphaStrategy
from vnpy.trader.object import BarData, TradeData
from vnpy.trader.utility import ArrayManager
from vnpy_ctastrategy.strategies.double_ma_strategy import DoubleMaStrategy


class XsLongShortStrategy(AlphaStrategy):
    """Equal-notional long top_k / short bottom_k, rebalanced every rebalance_days bars."""

    top_k: int = 10
    gross: float = 1.0
    rebalance_days: int = 3
    price_add: float = 0.05

    def on_init(self) -> None:
        self.bar_count = 0

    def on_trade(self, trade: TradeData) -> None:
        pass

    def on_bars(self, bars: dict[str, BarData]) -> None:
        rebalance = self.bar_count % self.rebalance_days == 0
        self.bar_count += 1
        if not rebalance:
            return
        signal = self.get_signal()
        if signal.is_empty():
            return
        signal = (
            signal.filter(pl.col("vt_symbol").is_in(list(bars)))
            .filter(pl.col("signal").is_not_null() & pl.col("signal").is_not_nan())
            .sort("signal", descending=True)
        )
        k = min(self.top_k, signal.height // 2)
        if k <= 0:
            return
        symbols = signal["vt_symbol"].to_list()
        per_leg = self.get_portfolio_value() * self.gross / (2 * k)
        targets: dict[str, float] = {}
        for vt_symbol in symbols[:k]:
            targets[vt_symbol] = per_leg / bars[vt_symbol].close_price
        for vt_symbol in symbols[-k:]:
            targets[vt_symbol] = -per_leg / bars[vt_symbol].close_price
        held = [vt_symbol for vt_symbol, pos in self.pos_data.items() if pos]
        for vt_symbol in set(held) | set(targets):
            self.set_target(vt_symbol, targets.get(vt_symbol, 0.0))
        self.execute_trading(bars, price_add=self.price_add)


class FastInitDoubleMaStrategy(DoubleMaStrategy):
    """DoubleMa whose ArrayManager only needs slow_window + 5 bars, so short eval windows trade."""

    def on_init(self) -> None:
        super().on_init()
        self.am = ArrayManager(self.slow_window + 5)
