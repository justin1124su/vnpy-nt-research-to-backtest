"""執行合成 CTA 策略回測；可選擇從 ClickHouse 讀取 K 線。"""

from __future__ import annotations

import argparse
import os
from datetime import UTC, datetime

from vnpy.trader.constant import Interval
from vnpy_ctastrategy.strategies.double_ma_strategy import DoubleMaStrategy
from vnpy_nt.cta import BacktestingEngine
from vnpy_nt.data import (
    ClickHouseBarLoader,
    binance_usdtm_defaults,
    resample_close_stamped,
    to_bar_data,
)

from examples._synthetic import make_bars


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clickhouse", action="store_true")
    args = parser.parse_args()
    symbol = "BTCUSDT"
    interval = Interval.MINUTE
    if args.clickhouse:
        loader = ClickHouseBarLoader(
            host=os.environ["CH_HOST"],
            port=int(os.getenv("CH_PORT", "8123")),
            user=os.getenv("CH_USER", "default"),
            password=os.environ.get("CH_PASSWORD", ""),
            database=os.getenv("CH_DATABASE", "crypto"),
        )
        frame = loader.load(
            [symbol],
            datetime.fromisoformat(os.environ["CH_T0"]).replace(tzinfo=UTC),
            datetime.fromisoformat(os.environ["CH_T1"]).replace(tzinfo=UTC),
        )
        sampled, dropped = resample_close_stamped(frame, "1m")
        print(f"ClickHouse 丟棄不完整 bucket：{dropped}")
        bars = to_bar_data(sampled, "1m")
    else:
        bars = make_bars([symbol], 2_000, interval=interval)
    defaults = binance_usdtm_defaults(pricetick=0.01)
    engine = BacktestingEngine()
    engine.set_parameters(
        vt_symbol=f"{symbol}.GLOBAL",
        interval=interval,
        start=bars[0].datetime,
        end=bars[-1].datetime,
        rate=float(defaults["rate"]),
        slippage=float(defaults["slippage"]),
        size=float(defaults["size"]),
        pricetick=float(defaults["pricetick"]),
        capital=1_000_000,
    )
    engine.add_strategy(DoubleMaStrategy, {})
    engine.set_history(bars)
    engine.run_backtesting()
    engine.calculate_result()
    print(engine.calculate_statistics(output=False))


if __name__ == "__main__":
    main()
