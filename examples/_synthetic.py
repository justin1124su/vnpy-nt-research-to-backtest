"""可重現的合成 Binance 風格 K 線。"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData

EXCHANGE = getattr(Exchange, "BINANCE", Exchange.GLOBAL)


def make_bars(
    symbols: list[str],
    periods: int,
    start: datetime = datetime(2020, 1, 1),
    interval: Interval = Interval.DAILY,
    seed: int = 7,
) -> list[BarData]:
    rng = np.random.default_rng(seed)
    step = timedelta(minutes=1) if interval == Interval.MINUTE else timedelta(days=1)
    bars: list[BarData] = []
    for symbol_index, symbol in enumerate(symbols):
        close = 100.0 + symbol_index
        for index in range(periods):
            open_price = close
            close = max(1.0, open_price * (1 + rng.normal(0.0002, 0.015)))
            high = max(open_price, close) * (1 + abs(rng.normal(0, 0.004)))
            low = min(open_price, close) * (1 - abs(rng.normal(0, 0.004)))
            bars.append(
                BarData(
                    symbol=symbol,
                    exchange=EXCHANGE,
                    datetime=start + index * step,
                    interval=interval,
                    open_price=round(open_price, 2),
                    high_price=round(high, 2),
                    low_price=round(max(0.01, low), 2),
                    close_price=round(close, 2),
                    volume=float(100 + rng.integers(0, 1000)),
                    turnover=round(close * 100, 2),
                    open_interest=0,
                    gateway_name="SYNTH",
                )
            )
    return bars


def bars_frame(bars: list[BarData]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "datetime": bar.datetime,
                "vt_symbol": bar.vt_symbol,
                "open": bar.open_price,
                "high": bar.high_price,
                "low": bar.low_price,
                "close": bar.close_price,
                "volume": bar.volume,
                "vwap": bar.turnover / bar.volume if bar.volume else bar.close_price,
            }
            for bar in bars
        ]
    )
