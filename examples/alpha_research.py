"""以合成 Alpha158 資料執行線性 walk-forward 研究與 OOS 回測。"""

from __future__ import annotations

import json
import tempfile

import pandas as pd
import polars as pl
from vnpy.alpha import AlphaLab
from vnpy.alpha.dataset.datasets.alpha_158 import Alpha158
from vnpy.alpha.strategy.strategies.equity_demo_strategy import EquityDemoStrategy
from vnpy.trader.constant import Interval
from vnpy_nt.alpha import BacktestingEngine
from vnpy_nt.data import bars_to_alpha_frame, to_alpha_lab
from vnpy_nt.research import LinearAlphaPipeline, WalkForwardSplitter, factor_report

from examples._synthetic import EXCHANGE, make_bars


def main() -> None:
    symbols = [f"COIN{index:02d}USDT" for index in range(30)]
    bars = make_bars(symbols, 520)
    raw = bars_to_alpha_frame(bars)
    raw["datetime"] = pd.to_datetime(raw["datetime"])
    dates = sorted(raw["datetime"].unique())
    dataset = Alpha158(
        pl.from_pandas(raw),
        train_period=(str(dates[0]), str(dates[299])),
        valid_period=(str(dates[300]), str(dates[349])),
        test_period=(str(dates[350]), str(dates[-1])),
    )
    dataset.prepare_data(max_workers=1)
    pipeline = LinearAlphaPipeline(
        model="ridge",
        alpha=1.0,
        corr_threshold=0.7,
        ic_min=0.01,
        splitter=WalkForwardSplitter(
            train_len=250,
            test_len=50,
            step=50,
            label_horizon=3,
            min_train=100,
        ),
    )
    result = pipeline.run(dataset)
    print(f"walk-forward folds={len(result.folds)} OOS rows={len(result.signals)}")

    with tempfile.TemporaryDirectory(prefix="vnpy-nt-alpha-") as lab_dir:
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
                    for symbol in symbols
                }
            ),
            encoding="utf-8",
        )
        oos = result.signals.copy()
        oos["datetime"] = pd.to_datetime(oos["datetime"])
        engine = BacktestingEngine(lab)
        engine.set_parameters(
            vt_symbols=[f"{symbol}.{EXCHANGE.value}" for symbol in symbols],
            interval=Interval.DAILY,
            start=bars[0].datetime,
            end=bars[-1].datetime,
            capital=1_000_000,
        )
        engine.add_strategy(
            EquityDemoStrategy,
            {},
            pl.from_pandas(oos[["datetime", "vt_symbol", "signal"]]),
        )
        engine.set_history(bars)
        engine.run_backtesting()
        engine.calculate_result()
        print(engine.calculate_statistics())

    closes = raw[["datetime", "vt_symbol", "close"]]
    report = factor_report(
        result.signals.rename(columns={"signal": "factor"}),
        closes,
        horizon=5,
    )
    print(report.summary)


if __name__ == "__main__":
    main()
