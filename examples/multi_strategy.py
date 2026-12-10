"""CTA 與 alpha sleeves 的風險平價月度再平衡範例。"""

from __future__ import annotations

import json
import tempfile

import polars as pl
from vnpy.alpha import AlphaLab
from vnpy.alpha.strategy.strategies.equity_demo_strategy import EquityDemoStrategy
from vnpy.trader.constant import Interval
from vnpy_ctastrategy.strategies.double_ma_strategy import DoubleMaStrategy
from vnpy_nt.data import to_alpha_lab
from vnpy_nt.portfolio import PortfolioAllocator, Sleeve

from examples._synthetic import EXCHANGE, make_bars


def main() -> None:
    symbol = "BTCUSDT"
    bars = make_bars([symbol], 520)
    signals = pl.DataFrame(
        {
            "datetime": [bar.datetime for bar in bars],
            "vt_symbol": [bar.vt_symbol for bar in bars],
            "signal": [1.0 if index % 20 < 10 else -1.0 for index, bar in enumerate(bars)],
        }
    )
    with tempfile.TemporaryDirectory(prefix="vnpy-nt-multi-") as lab_dir:
        lab = AlphaLab(lab_dir)
        to_alpha_lab(lab, bars)
        lab.contract_path.write_text(
            json.dumps(
                {
                    f"{symbol}.{EXCHANGE.value}": {
                        "long_rate": 0.0005,
                        "short_rate": 0.0005,
                        "size": 1,
                        "pricetick": 0.01,
                    }
                }
            ),
            encoding="utf-8",
        )
        sleeves = [
            Sleeve(
                name="cta",
                kind="cta",
                strategy_class=DoubleMaStrategy,
                setting={},
                symbols=[f"{symbol}.{EXCHANGE.value}"],
                base_capital=500_000,
                engine_parameters={
                    "interval": Interval.DAILY,
                    "pricetick": 0.01,
                },
            ),
            Sleeve(
                name="alpha",
                kind="alpha",
                strategy_class=EquityDemoStrategy,
                setting={},
                symbols=[f"{symbol}.{EXCHANGE.value}"],
                base_capital=500_000,
                engine_parameters={
                    "interval": Interval.DAILY,
                    "lab": lab,
                    "signal_df": signals,
                },
            ),
        ]
        allocator = PortfolioAllocator(
            sleeves,
            weight_method="risk_parity",
            schedule="M",
            lookback=20,
            drift_threshold=0.1,
        )
        result = allocator.run(bars)
        print(result.tail())


if __name__ == "__main__":
    main()
