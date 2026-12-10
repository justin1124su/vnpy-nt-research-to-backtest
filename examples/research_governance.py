"""Exercise trial logging, locked holdout, hypotheses and factor registry."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
from vnpy.trader.constant import Interval
from vnpy_ctastrategy.strategies.double_ma_strategy import DoubleMaStrategy
from vnpy_nt import (
    FactorCard,
    FactorRegistry,
    evaluate_holdout,
    lock_holdout,
    read_trials,
    validate_hypothesis,
)
from vnpy_nt.cta import BacktestingEngine as CtaBacktestingEngine
from vnpy_nt.portfolio import PortfolioAllocator, Sleeve
from vnpy_nt.snapshot import read_snapshot, write_snapshot

from examples._synthetic import bars_frame, make_bars

HYPOTHESIS_TEXT = """# 策略編號：MOM-001

## 取用的共享特徵
使用 close 的五日移動平均。

## 對手盤
- [x] 行為偏差
- [ ] 制度限制
- [ ] 風險偏好

### 經濟機制
交易者對近期趨勢反應不足，造成報酬延續。

## 目標 Regime
市場流動性充足且趨勢持續。

## 退役條件（Kill Criteria）
若樣本外 RankIC 連續六個月低於零則退役。
"""


def _restore_readonly_outputs(root: Path) -> None:
    for snapshot_name in ("holdout", "backtest-bars"):
        snapshot = root / snapshot_name
        if snapshot.exists():
            snapshot.chmod(0o755)
            for child in snapshot.iterdir():
                child.chmod(0o644)
    for name in ("holdout.lock.json", "holdout.evaluated.json"):
        path = root / name
        if path.exists():
            path.chmod(0o644)


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary_root:
        root = Path(temporary_root)
        try:
            bars = pd.DataFrame(
                {
                    "symbol": ["BTCUSDT"] * 400,
                    "ts": pd.date_range(
                        "2023-01-01",
                        periods=400,
                        freq="D",
                        tz="UTC",
                    ),
                    "close": [100 + index for index in range(400)],
                }
            )
            research, lock = lock_holdout(
                bars,
                root,
                "holdout",
                days=365,
                interval="1d",
            )
            backtest_bars = make_bars(["BTCUSDT"], 120)
            backtest_frame = bars_frame(backtest_bars)
            backtest_frame["symbol"] = backtest_frame["vt_symbol"].str.split(".").str[0]
            backtest_frame["ts"] = pd.to_datetime(
                backtest_frame["datetime"],
                utc=True,
            )
            snapshot_path = write_snapshot(
                backtest_frame,
                root,
                "backtest-bars",
                interval="1d",
            )
            _, backtest_manifest = read_snapshot(snapshot_path)

            def evaluate(frame: pd.DataFrame) -> dict:
                holdout = frame.loc[
                    pd.to_datetime(frame["ts"], utc=True)
                    > pd.Timestamp(lock.holdout_start)
                ]
                return {
                    "holdout_rows": len(holdout),
                    "mean_close": float(holdout["close"].mean()),
                }

            metrics = evaluate_holdout(
                root,
                "holdout",
                evaluate,
                context=research.tail(5),
                trials_log=root / "trials.csv",
            )
            engine = CtaBacktestingEngine()
            engine.data_hash = backtest_manifest.sha256
            engine.trials_log = root / "trials.csv"
            engine.set_parameters(
                vt_symbol=backtest_bars[0].vt_symbol,
                interval=Interval.DAILY,
                start=backtest_bars[0].datetime,
                end=backtest_bars[-1].datetime,
                rate=0,
                slippage=0,
                size=1,
                pricetick=0,
                capital=100_000,
            )
            engine.add_strategy(DoubleMaStrategy, {})
            engine.set_history(backtest_bars)
            engine.run_backtesting()
            engine.calculate_result()
            engine.calculate_statistics(output=False)
            allocator = PortfolioAllocator(
                [
                    Sleeve(
                        name="hash_demo",
                        kind="cta",
                        strategy_class=DoubleMaStrategy,
                        setting={},
                        symbols=[backtest_bars[0].vt_symbol],
                        base_capital=100_000,
                        engine_parameters={"interval": Interval.DAILY},
                    )
                ],
                weight_method={"hash_demo": 1.0},
                schedule=None,
                rate=0,
                slippage=0,
            )
            allocator.run(
                backtest_bars,
                data_hash=backtest_manifest.sha256,
                trials_log=root / "trials.csv",
            )

            feature_data = bars.head(20).rename(columns={"ts": "datetime"}).copy()
            feature_data["vt_symbol"] = "BTCUSDT"
            feature_data["open"] = feature_data["close"] - 0.5
            feature_data["high"] = feature_data["close"] + 1
            feature_data["low"] = feature_data["close"] - 1
            feature_data["vwap"] = feature_data["close"]
            registry = FactorRegistry(root / "factors.json")
            registry.register(
                FactorCard(
                    name="close_mean_5",
                    expression="close.rolling(5).mean()",
                    description="Five-bar close mean",
                    inputs=["close"],
                    lag_bars=0,
                )
            )

            def compute(frame: pd.DataFrame) -> pd.DataFrame:
                result = frame[["datetime", "vt_symbol"]].copy()
                result["close_mean_5"] = frame.groupby("vt_symbol")[
                    "close"
                ].transform(lambda values: values.rolling(5, min_periods=1).mean())
                return result

            report = registry.check(
                "close_mean_5",
                compute,
                feature_data,
                [feature_data.loc[10, "datetime"]],
            )

            hypothesis_path = root / "MOM-001.md"
            hypothesis_path.write_text(HYPOTHESIS_TEXT, encoding="utf-8")
            hypothesis = validate_hypothesis(
                hypothesis_path,
                require_commit=False,
            )
            trials = read_trials(root / "trials.csv")
            print(
                f"holdout_rows={metrics['holdout_rows']} "
                f"trial_rows={len(trials)} hypothesis={hypothesis.strategy_id}"
            )
            print(
                f"factor_perturbation_passed={report.passed} "
                f"status={registry.to_frame().iloc[0]['perturbation_status']}"
            )
        finally:
            _restore_readonly_outputs(root)


if __name__ == "__main__":
    main()
