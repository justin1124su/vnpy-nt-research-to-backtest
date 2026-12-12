from __future__ import annotations

import hashlib
import json
from datetime import datetime

import pandas as pd
import polars as pl
import vnpy_nt.portfolio as portfolio_module
from vnpy.alpha.strategy.backtesting import BacktestingEngine as VnpyAlphaEngine
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData
from vnpy_ctastrategy.backtesting import BacktestingEngine as VnpyCtaEngine
from vnpy_nt.alpha import BacktestingEngine as AlphaBacktestingEngine
from vnpy_nt.cta import BacktestingEngine as CtaBacktestingEngine
from vnpy_nt.portfolio import PortfolioAllocator, RiskOverlay, Sleeve, SleeveResult
from vnpy_nt.research import (
    LgbAlphaPipeline,
    LinearAlphaPipeline,
    WalkForwardSplitter,
    factor_report,
)
from vnpy_nt.trials import default_trials_log, log_trial, read_trials


def test_log_trial_appends_header_once_and_hashes_params_stably(tmp_path) -> None:
    path = tmp_path / "trials.csv"
    first = log_trial(
        path,
        kind="test",
        params={"alpha": 1, "nested": {"a": 2, "b": 3}},
        metrics={"score": 0.5},
        run_id="first",
    )
    second = log_trial(
        path,
        kind="test",
        params={"nested": {"b": 3, "a": 2}, "alpha": 1},
        metrics={"score": 0.6},
        run_id="second",
    )

    rows = read_trials(path)
    assert first["param_hash"] == second["param_hash"]
    assert rows["run_id"].tolist() == ["first", "second"]
    assert rows["n_cumulative"].tolist() == [1, 2]
    assert len(rows.columns) == 11
    assert path.read_text(encoding="utf-8").splitlines().count(
        "run_id,timestamp_utc,kind,param_hash,params_json,data_hash,hypothesis_hash,"
        "metrics_json,verdict,notes,n_cumulative"
    ) == 1


def _factor_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    factor_rows = []
    close_rows = []
    for day_index, day in enumerate(pd.date_range("2024-01-01", periods=4, freq="D")):
        for symbol_index in range(4):
            symbol = f"S{symbol_index}"
            factor_rows.append(
                {
                    "datetime": day,
                    "vt_symbol": symbol,
                    "factor": symbol_index + day_index / 10,
                }
            )
            close_rows.append(
                {
                    "datetime": day,
                    "vt_symbol": symbol,
                    "close": 100 + symbol_index + day_index * (symbol_index + 1),
                }
            )
    factors = pd.DataFrame(factor_rows)
    factors.attrs["snapshot_sha256"] = "factor-snapshot"
    return factors, pd.DataFrame(close_rows)


def _pipeline_data() -> pd.DataFrame:
    rows = []
    for day_index, day in enumerate(pd.date_range("2024-01-01", periods=12, freq="D")):
        for symbol_index in range(6):
            value = float(symbol_index + day_index % 3)
            rows.append(
                {
                    "datetime": day,
                    "vt_symbol": f"S{symbol_index}",
                    "feature": value,
                    "label": value * 0.1 + symbol_index / 100,
                }
            )
    frame = pd.DataFrame(rows)
    frame.attrs["snapshot_sha256"] = "pipeline-snapshot"
    return frame


def _linear_pipeline() -> LinearAlphaPipeline:
    return LinearAlphaPipeline(
        WalkForwardSplitter(train_len=4, test_len=2, step=2, label_horizon=1),
        ic_min=0,
    )


def _lgb_pipeline() -> LgbAlphaPipeline:
    return LgbAlphaPipeline(
        WalkForwardSplitter(train_len=4, test_len=2, step=2, label_horizon=1),
        params={"min_data_in_leaf": 1, "num_leaves": 3, "verbosity": -1},
        num_boost_round=3,
        early_stopping_rounds=1,
        feature_screen=False,
    )


def _bar() -> BarData:
    return BarData(
        symbol="BTCUSDT",
        exchange=Exchange.GLOBAL,
        datetime=datetime(2024, 1, 1),
        interval=Interval.DAILY,
        open_price=100,
        high_price=101,
        low_price=99,
        close_price=100,
        volume=10,
        turnover=1000,
        open_interest=0,
        gateway_name="TEST",
    )


def _stats() -> dict:
    return {
        "total_return": 1.0,
        "annual_return": 2.0,
        "sharpe_ratio": 0.5,
        "max_ddpercent": -1.0,
        "total_trade_count": 3,
    }


def test_all_research_and_backtest_hooks_use_env_and_noop_when_unset(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "hooks.csv"
    monkeypatch.setenv("VNPY_NT_TRIALS_LOG", str(path))
    assert default_trials_log() == path

    factors, closes = _factor_inputs()
    report = factor_report(factors, closes, n_quantiles=2)
    assert report.daily_ic is not None

    data = _pipeline_data()
    linear = _linear_pipeline().run(data, ["feature"])
    lgb_result = _lgb_pipeline().run(data, ["feature"])
    assert linear.folds and lgb_result.folds

    monkeypatch.setattr(VnpyCtaEngine, "calculate_statistics", lambda self, **kwargs: _stats())
    monkeypatch.setattr(VnpyAlphaEngine, "calculate_statistics", lambda self: _stats())
    monkeypatch.setattr(VnpyCtaEngine, "add_strategy", lambda self, strategy_class, setting: None)
    monkeypatch.setattr(
        VnpyAlphaEngine,
        "add_strategy",
        lambda self, strategy_class, setting, signal_df: None,
    )

    class Strategy:
        pass

    cta_engine = CtaBacktestingEngine()
    cta_engine.data_hash = "cta-explicit"
    cta_engine.set_parameters(
        "BTCUSDT.GLOBAL",
        Interval.MINUTE,
        datetime(2024, 1, 1),
        0.001,
        0,
        1,
        0,
        capital=1000,
    )
    cta_engine.add_strategy(Strategy, {"lookback": 5})
    cta_engine.calculate_statistics()

    class Lab:
        def load_contract_setttings(self) -> dict:
            return {}

    alpha_engine = AlphaBacktestingEngine(Lab())
    alpha_engine.data_hash = "alpha-explicit"
    alpha_engine.set_parameters(
        ["BTCUSDT.GLOBAL"],
        Interval.MINUTE,
        datetime(2024, 1, 1),
        datetime(2024, 1, 2),
        capital=1000,
    )
    alpha_engine.add_strategy(Strategy, {"lookback": 5}, pl.DataFrame())
    alpha_engine.calculate_statistics()

    sleeve = Sleeve(
        name="only",
        kind="cta",
        strategy_class=Strategy,
        setting={},
        symbols=["BTCUSDT.GLOBAL"],
        base_capital=1000,
    )
    allocator = PortfolioAllocator([sleeve], schedule=None)
    monkeypatch.setattr(
        allocator,
        "_run_sleeve",
        lambda *_: SleeveResult(
            pd.DataFrame(columns=["datetime", "vt_symbol", "signed_qty", "price"]),
            pd.Series([1.0], index=[datetime(2024, 1, 1).date()]),
            pd.DataFrame(),
        ),
    )
    allocator.run([_bar()], data_hash="portfolio-explicit")

    rows = read_trials(path)
    assert set(rows["kind"]) == {
        "factor_report",
        "linear_alpha_pipeline",
        "lgb_alpha_pipeline",
        "cta_backtest",
        "alpha_backtest",
        "portfolio",
    }
    assert len(rows) == 6
    assert rows.loc[rows["kind"] == "factor_report", "data_hash"].iloc[0] == "factor-snapshot"
    linear_row = rows.loc[rows["kind"] == "linear_alpha_pipeline"].iloc[0]
    assert json.loads(linear_row["params_json"])["splitter"]["train_len"] == 4
    assert json.loads(linear_row["metrics_json"])["fold_count"] > 0
    cta_row = rows.loc[rows["kind"] == "cta_backtest"].iloc[0]
    assert cta_row["data_hash"] == "cta-explicit"
    cta_params = json.loads(cta_row["params_json"])
    assert cta_params["strategy_class"] == "Strategy"
    assert cta_params["set_parameters"]["vt_symbol"] == "BTCUSDT.GLOBAL"
    assert cta_params["setting"] == {"lookback": 5}
    assert json.loads(cta_row["metrics_json"])["total_trade_count"] == 3
    portfolio_row = rows.loc[rows["kind"] == "portfolio"].iloc[0]
    assert (
        rows.loc[rows["kind"] == "alpha_backtest", "data_hash"].iloc[0]
        == "alpha-explicit"
    )
    assert portfolio_row["data_hash"] == "portfolio-explicit"
    assert json.loads(portfolio_row["metrics_json"])["final_equity"] == 1000

    monkeypatch.delenv("VNPY_NT_TRIALS_LOG")
    factor_report(factors, closes, n_quantiles=2)
    _linear_pipeline().run(data, ["feature"])
    _lgb_pipeline().run(data, ["feature"])
    cta_engine.calculate_statistics()
    alpha_engine.calculate_statistics()
    allocator.run([_bar()])
    assert len(read_trials(path)) == 6


def test_explicit_trials_log_overrides_unset_environment(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("VNPY_NT_TRIALS_LOG", raising=False)
    path = tmp_path / "explicit.csv"
    factors, closes = _factor_inputs()
    factor_report(factors, closes, n_quantiles=2, trials_log=path)
    data = _pipeline_data()
    _linear_pipeline().run(data, ["feature"], trials_log=path)
    _lgb_pipeline().run(data, ["feature"], trials_log=path)

    rows = read_trials(path)
    assert len(rows) == 3
    assert rows["kind"].tolist() == [
        "factor_report",
        "linear_alpha_pipeline",
        "lgb_alpha_pipeline",
    ]


def test_portfolio_trial_records_sleeve_hypothesis_hash(tmp_path, monkeypatch) -> None:
    bar = _bar()

    class FakeEngine:
        def __init__(self) -> None:
            self.trades = {}

        def set_hypothesis(self, path) -> None:
            self.hypothesis_path = path

        def set_parameters(self, **kwargs) -> None:
            self.vt_symbol = kwargs["vt_symbol"]

        def add_strategy(self, *args) -> None:
            pass

        def set_history(self, history) -> None:
            self.history = history

        def run_backtesting(self) -> None:
            self._trial_hypothesis_hash = "hypothesis-sha256"

        def calculate_result(self) -> pd.DataFrame:
            return pd.DataFrame({"net_pnl": [0.0]}, index=[bar.datetime.date()])

    monkeypatch.setattr(portfolio_module, "CtaBacktestingEngine", FakeEngine)
    sleeve = Sleeve(
        name="only",
        kind="cta",
        strategy_class=object,
        setting={},
        symbols=["BTCUSDT.GLOBAL"],
        base_capital=100,
        hypothesis="HYPOTHESIS.md",
    )
    path = tmp_path / "trials.csv"

    risk = RiskOverlay(vol_target=0.15, lookback=30, min_obs=10)
    PortfolioAllocator([sleeve], schedule=None, risk=risk, min_periods=10).run(
        [bar],
        trials_log=path,
    )

    row = read_trials(path).iloc[0]
    sleeve_hypotheses = {"only": "hypothesis-sha256"}
    expected_hash = hashlib.sha256(
        json.dumps(sleeve_hypotheses, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert json.loads(row["params_json"])["sleeve_hypotheses"] == sleeve_hypotheses
    assert json.loads(row["params_json"])["risk"]["vol_target"] == 0.15
    assert json.loads(row["params_json"])["risk"]["lookback"] == 30
    assert json.loads(row["params_json"])["min_periods"] == 10
    assert row["hypothesis_hash"] == expected_hash
