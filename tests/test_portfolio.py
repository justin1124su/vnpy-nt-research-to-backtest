import json
import subprocess
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest
import vnpy_nt.portfolio as portfolio_module
from vnpy.alpha import AlphaLab
from vnpy.alpha.strategy.template import AlphaStrategy
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData, TradeData
from vnpy_ctastrategy.strategies.double_ma_strategy import DoubleMaStrategy
from vnpy_nt.alpha import BacktestingEngine as AlphaBacktestingEngine
from vnpy_nt.cta import BacktestingEngine as CtaBacktestingEngine
from vnpy_nt.hypothesis import prepare_engine_hypothesis
from vnpy_nt.portfolio import PortfolioAllocator, Sleeve, SleeveResult


class DummyStrategy:
    pass


def _sleeve(name: str, capital: float = 100.0) -> Sleeve:
    return Sleeve(name, "cta", DummyStrategy, {}, ["BTCUSDT.GLOBAL"], capital)


def _bars() -> list[BarData]:
    start = datetime(2024, 1, 1)
    return [
        BarData(
            symbol="BTCUSDT",
            exchange=Exchange.GLOBAL,
            datetime=start + timedelta(days=index),
            interval=Interval.DAILY,
            open_price=100 + index,
            high_price=102 + index,
            low_price=99 + index,
            close_price=101 + index,
            volume=100,
            turnover=10_000,
            open_interest=0,
            gateway_name="TEST",
        )
        for index in range(3)
    ]


PORTFOLIO_A_SYMBOL = "AUSDT.GLOBAL"
PORTFOLIO_B_SYMBOL = "BUSDT.GLOBAL"
PORTFOLIO_START = datetime(2024, 1, 1)


class PortfolioHoldAlphaStrategy(AlphaStrategy):
    open_datetime = PORTFOLIO_START

    def on_init(self) -> None:
        self.open_sent = False

    def on_bars(self, bars: dict[str, BarData]) -> None:
        if self.strategy_engine.datetime != self.open_datetime or self.open_sent:
            return
        bar = bars[PORTFOLIO_A_SYMBOL]
        self.buy(PORTFOLIO_A_SYMBOL, bar.close_price * 1.1, 10)
        self.open_sent = True

    def on_trade(self, trade: TradeData) -> None:
        pass


def _portfolio_delisting_fixture(tmp_path) -> tuple[AlphaLab, list[BarData]]:
    symbols = (PORTFOLIO_A_SYMBOL, PORTFOLIO_B_SYMBOL)
    lab = AlphaLab(str(tmp_path / "alpha-lab"))
    lab.contract_path.write_text(
        json.dumps(
            {
                symbol: {
                    "long_rate": 0.0,
                    "short_rate": 0.0,
                    "size": 1.0,
                    "pricetick": 0.01,
                }
                for symbol in symbols
            }
        ),
        encoding="utf-8",
    )
    bars = []
    for day in range(8):
        dt = PORTFOLIO_START + timedelta(days=day)
        for vt_symbol, symbol in (
            (PORTFOLIO_A_SYMBOL, "AUSDT"),
            (PORTFOLIO_B_SYMBOL, "BUSDT"),
        ):
            if vt_symbol == PORTFOLIO_A_SYMBOL and day > 4:
                continue
            bars.append(
                BarData(
                    symbol=symbol,
                    exchange=Exchange.GLOBAL,
                    datetime=dt,
                    interval=Interval.DAILY,
                    open_price=100,
                    high_price=101,
                    low_price=99,
                    close_price=100,
                    volume=100,
                    turnover=10_000,
                    open_interest=0,
                    gateway_name="TEST",
                )
            )
    return lab, bars


def _result(name: str, side: float = 1.0) -> SleeveResult:
    bars = _bars()
    trade = {
        "datetime": bars[0].datetime,
        "vt_symbol": bars[0].vt_symbol,
        "signed_qty": side,
        "price": bars[0].open_price,
    }
    return SleeveResult(
        trades=pd.DataFrame([trade]),
        daily_pnl=pd.Series([1.0, 1.0, 1.0], index=[bar.datetime.date() for bar in bars]),
        daily_positions=pd.DataFrame(
            {
                "date": [bar.datetime.date() for bar in bars],
                "vt_symbol": [bar.vt_symbol for bar in bars],
                "position": [side, side, side],
            }
        ),
    )


def test_one_sleeve_no_rebalance_matches_base_pnl() -> None:
    bars = _bars()
    allocator = PortfolioAllocator(
        [_sleeve("only")],
        weight_method={"only": 1},
        schedule=None,
        rate=0,
        slippage=0,
    )
    result = allocator.replay({"only": _result("only")}, bars)

    np.testing.assert_allclose(result["net_pnl"], [1, 1, 1], atol=1e-12)
    np.testing.assert_allclose(result["only_contribution"], [1, 1, 1], atol=1e-12)
    assert result["equity"].iloc[-1] == 103


def test_overlay_pnl_updates_equity_before_next_sleeve_rebalance() -> None:
    bars = _bars()
    dates = [bar.datetime.date() for bar in bars]
    sleeves = [_sleeve("a"), _sleeve("b")]
    results = {}
    for sleeve in sleeves:
        result = _result(sleeve.name)
        result.trades = pd.DataFrame(
            columns=["datetime", "vt_symbol", "signed_qty", "price"]
        )
        result.daily_pnl[:] = 0.0
        result.daily_funding = pd.Series(
            [10.0, 0.0, 0.0] if sleeve.name == "a" else [0.0, 0.0, 0.0],
            index=dates,
        )
        results[sleeve.name] = result
    allocator = PortfolioAllocator(
        sleeves,
        weight_method={"a": 0.5, "b": 0.5},
        schedule="D",
        rate=0,
        slippage=0,
    )

    replayed = allocator.replay(results, bars)

    assert replayed["equity"].iloc[0] == pytest.approx(210)
    assert replayed["a_scale"].iloc[1] == pytest.approx(1.05)
    assert replayed["b_scale"].iloc[1] == pytest.approx(1.05)
    assert replayed["funding"].iloc[0] == pytest.approx(10)


@pytest.mark.parametrize(
    ("daily_overlay", "message"),
    [
        ([], "invalid sleeve replay dimensions"),
        ([np.nan], "overlays must be finite"),
    ],
)
def test_core_replay_validates_daily_overlay(
    daily_overlay: list[float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        portfolio_module._core.replay_portfolio(
            [],
            [],
            [],
            [],
            [],
            [],
            [0.0],
            [1.0],
            [100.0],
            [100.0],
            [pd.Timestamp("2024-01-01", tz="UTC").value],
            [100.0],
            1,
            1,
            1,
            [False],
            None,
            0.0,
            0.0,
            1.0,
            daily_overlay,
        )


def test_cta_sleeve_rejects_contract_size_different_from_allocator() -> None:
    sleeve = _sleeve("wrong_size")
    sleeve.engine_parameters["size"] = 2
    allocator = PortfolioAllocator([sleeve], size=1)

    with pytest.raises(ValueError, match="v1.*contract size"):
        allocator._run_sleeve(sleeve, {sleeve.symbols[0]: _bars()})


def test_alpha_sleeve_rejects_contract_size_different_from_allocator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeAlphaEngine:
        def __init__(self, lab, **kwargs) -> None:
            self.sizes = {}

        def set_parameters(self, **kwargs) -> None:
            self.sizes = {kwargs["vt_symbols"][0]: 2}

    monkeypatch.setattr(
        portfolio_module, "AlphaBacktestingEngine", FakeAlphaEngine
    )
    bars = _bars()
    sleeve = Sleeve(
        name="wrong_size",
        kind="alpha",
        strategy_class=DummyStrategy,
        setting={},
        symbols=[bars[0].vt_symbol],
        base_capital=100,
        engine_parameters={"lab": object(), "signal_df": object()},
    )
    allocator = PortfolioAllocator([sleeve], size=1)

    with pytest.raises(ValueError, match="v1.*contract size"):
        allocator._run_sleeve(sleeve, {sleeve.symbols[0]: bars})


def test_alpha_delisting_cost_is_scaled_as_a_portfolio_overlay(tmp_path) -> None:
    lab, bars = _portfolio_delisting_fixture(tmp_path)
    signal_df = pl.DataFrame()
    setting = {"open_datetime": PORTFOLIO_START}
    sleeve = Sleeve(
        name="alpha",
        kind="alpha",
        strategy_class=PortfolioHoldAlphaStrategy,
        setting=setting,
        symbols=[PORTFOLIO_A_SYMBOL, PORTFOLIO_B_SYMBOL],
        base_capital=1_000,
        engine_parameters={
            "lab": lab,
            "signal_df": signal_df,
            "delist_penalty": 0.1,
        },
    )
    allocator = PortfolioAllocator(
        [sleeve],
        weight_method={"alpha": 1.0},
        schedule=None,
        rate=0,
        slippage=0,
    )

    output = allocator.run(bars)
    sleeve_result = allocator.sleeve_results["alpha"]
    assert sleeve_result.daily_delist is not None
    expected_delist = (
        sleeve_result.daily_delist.reindex(output.index, fill_value=0)
        * output["alpha_scale"]
    ).sum()

    standalone = AlphaBacktestingEngine(lab, delist_penalty=0.1)
    standalone.set_parameters(
        vt_symbols=[PORTFOLIO_A_SYMBOL, PORTFOLIO_B_SYMBOL],
        interval=Interval.DAILY,
        start=PORTFOLIO_START,
        end=PORTFOLIO_START + timedelta(days=7),
        capital=1_000,
    )
    standalone.add_strategy(
        PortfolioHoldAlphaStrategy,
        setting,
        signal_df,
    )
    standalone.set_history(bars)
    standalone.run_backtesting()
    standalone_daily = standalone.calculate_result()

    assert standalone_daily is not None
    assert standalone_daily["delist_cost"].sum() == pytest.approx(100)
    assert sleeve_result.daily_pnl.sum() == pytest.approx(0)
    assert output["delist"].sum() == pytest.approx(expected_delist)
    assert output["delist"].sum() == pytest.approx(100)
    assert output["equity"].iloc[-1] == pytest.approx(
        standalone.cash + standalone.get_holding_value()
    )
    assert output["equity"].iloc[-1] == pytest.approx(900)


@pytest.mark.parametrize("kind", ["cta", "alpha"])
@pytest.mark.parametrize("with_hypothesis", [False, True])
def test_portfolio_sleeve_hypothesis_enforces_environment(
    tmp_path,
    monkeypatch,
    kind: str,
    with_hypothesis: bool,
) -> None:
    class FakeEngine:
        def __init__(self, lab=None, **kwargs) -> None:
            self.trades = {}
            self.sizes = {}

        def set_hypothesis(self, path) -> None:
            self._hypothesis_path = path
            self._hypothesis_require_commit = True

        def set_parameters(self, **kwargs) -> None:
            self._alpha = "vt_symbols" in kwargs
            if self._alpha:
                self.sizes = dict.fromkeys(kwargs["vt_symbols"], 1.0)

        def add_strategy(self, *args) -> None:
            pass

        def set_history(self, history) -> None:
            self.history = history

        def run_backtesting(self) -> None:
            prepare_engine_hypothesis(self)

        def calculate_result(self) -> pd.DataFrame:
            day = _bars()[0].datetime.date()
            if self._alpha:
                return pd.DataFrame({"date": [day], "net_pnl": [0.0]})
            return pd.DataFrame({"net_pnl": [0.0]}, index=[day])

    monkeypatch.setattr(portfolio_module, "CtaBacktestingEngine", FakeEngine)
    monkeypatch.setattr(portfolio_module, "AlphaBacktestingEngine", FakeEngine)
    monkeypatch.setenv("VNPY_NT_REQUIRE_HYPOTHESIS", "1")

    hypothesis_path = None
    if with_hypothesis:
        repo = tmp_path / "hypothesis-repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        hypothesis_path = repo / "HYPOTHESIS.md"
        hypothesis_path.write_text(
            """# 策略編號：MOM-TEST

## 取用的共享特徵
使用 lagged momentum。

## 對手盤
- [x] 行為偏差
- [ ] 制度限制
- [ ] 風險偏好

### 經濟機制
價格對新資訊反應不足。

## 目標 Regime
趨勢延續且流動性充足。

## 退役條件（Kill Criteria）
RankIC 持續低於零。
""",
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(repo), "add", "HYPOTHESIS.md"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-q",
                "-m",
                "Commit hypothesis",
            ],
            check=True,
        )

    engine_parameters = {}
    if kind == "alpha":
        engine_parameters = {"lab": object(), "signal_df": object()}
    sleeve = Sleeve(
        name="hypothesis",
        kind=kind,
        strategy_class=DummyStrategy,
        setting={},
        symbols=["BTCUSDT.GLOBAL"],
        base_capital=100,
        engine_parameters=engine_parameters,
        hypothesis=hypothesis_path,
    )
    allocator = PortfolioAllocator([sleeve], schedule=None)

    if with_hypothesis:
        result = allocator._run_sleeve(sleeve, {sleeve.symbols[0]: _bars()})
        assert not result.daily_pnl.empty
    else:
        with pytest.raises(RuntimeError, match="requires a strategy hypothesis"):
            allocator._run_sleeve(sleeve, {sleeve.symbols[0]: _bars()})


def test_opposing_same_timestamp_trades_are_netted_before_costs() -> None:
    bars = _bars()
    allocator = PortfolioAllocator(
        [_sleeve("long"), _sleeve("short")],
        schedule=None,
        rate=0.01,
    )
    result = allocator.replay(
        {"long": _result("long", 1), "short": _result("short", -1)},
        bars,
    )

    assert result["cost"].iloc[0] == 0
    assert result["turnover"].iloc[0] == 0


def test_rebalance_and_sleeve_trade_at_open_net_with_utc_nanoseconds() -> None:
    bars = _bars()
    bars[0].close_price = 101
    bars[1].open_price = 101
    bars[1].close_price = 102
    result = _result("only")
    result.daily_pnl.iloc[:] = 0.0
    result.trades = pd.DataFrame(
        [
            {
                "datetime": bars[0].datetime,
                "vt_symbol": bars[0].vt_symbol,
                "signed_qty": 1.0,
                "price": 100.0,
            },
            {
                "datetime": pd.Timestamp(bars[1].datetime, tz="UTC"),
                "vt_symbol": bars[1].vt_symbol,
                "signed_qty": -0.009 / 1.009,
                "price": 101.0,
            },
        ]
    )
    allocator = PortfolioAllocator(
        [_sleeve("only")],
        weight_method={"only": 1},
        schedule="D",
        rate=0.001,
        slippage=0,
    )

    replayed = allocator.replay({"only": result}, bars)

    assert replayed["cost"].iloc[1] == pytest.approx(0, abs=1e-9)
    assert replayed["turnover"].iloc[1] == pytest.approx(0, abs=1e-9)
    assert replayed["net_pnl"].iloc[1] == pytest.approx(1, abs=1e-9)
    assert replayed["equity"].iloc[1] == pytest.approx(101.9, abs=1e-9)


def test_replay_matrix_handles_missing_date_and_trade_only_symbol() -> None:
    all_bars = _bars()
    bars = [all_bars[0], all_bars[2]]
    for bar in bars:
        bar.datetime = pd.Timestamp(bar.datetime, tz="UTC")
    bars[0].close_price = 110
    bars[1].open_price = 120
    bars[1].close_price = 120
    result = _result("only")
    result.daily_pnl.iloc[:] = 0.0
    result.trades = pd.DataFrame(
        [
            {
                "datetime": bars[0].datetime,
                "vt_symbol": bars[0].vt_symbol,
                "signed_qty": 1.0,
                "price": 100.0,
            },
            {
                "datetime": bars[0].datetime,
                "vt_symbol": "ETHUSDT.GLOBAL",
                "signed_qty": 1.0,
                "price": 1.0,
            },
        ]
    )
    allocator = PortfolioAllocator(
        [_sleeve("only")],
        weight_method={"only": 1},
        schedule="D",
        rate=0,
        slippage=0,
    )
    bar_frame = allocator._daily_bar_frame(
        bars,
        [bar.datetime.date() for bar in all_bars],
    )

    replayed = allocator.replay({"only": result}, bars)

    assert bar_frame["open_timestamp"].dtype == np.dtype("int64")
    assert int(bar_frame.iloc[0]["open_timestamp"]) == pd.Timestamp(bars[0].datetime).value
    np.testing.assert_allclose(replayed["deferred_rebalance_qty"], [0, 0.18, 0.09])


def test_target_weights_use_only_prior_returns() -> None:
    allocator = PortfolioAllocator(
        [_sleeve("a"), _sleeve("b")],
        weight_method="inverse_vol",
        lookback=3,
        schedule=None,
    )
    returns = np.random.default_rng(8).normal(size=(10, 2))
    changed = returns.copy()
    changed[6:] *= 1_000

    np.testing.assert_allclose(
        allocator._target_weights(returns)[:6],
        allocator._target_weights(changed)[:6],
    )


def test_risk_parity_is_covariance_scale_invariant() -> None:
    allocator = PortfolioAllocator(
        [_sleeve("a"), _sleeve("b")],
        weight_method="risk_parity",
    )
    equal = np.array([0.5, 0.5])
    covariance = np.diag([0.0002**2, 0.0008**2])

    weights = allocator._risk_parity(covariance, equal)
    scaled_weights = allocator._risk_parity(covariance * 1e6, equal)

    np.testing.assert_allclose(weights, [0.8, 0.2], atol=1e-3)
    np.testing.assert_allclose(weights, scaled_weights, atol=1e-12)


def test_drift_and_monthly_weekly_schedules() -> None:
    dates = [
        pd.Timestamp(value).date()
        for value in ["2024-01-29", "2024-01-30", "2024-02-01", "2024-02-05", "2024-02-06"]
    ]
    monthly = PortfolioAllocator([_sleeve("a"), _sleeve("b")], schedule="M")
    weekly = PortfolioAllocator([_sleeve("a"), _sleeve("b")], schedule="W")
    assert monthly._schedule_flags(dates) == [True, False, True, False, False]
    assert weekly._schedule_flags(dates) == [True, False, False, True, False]

    bars = _bars()
    drift = PortfolioAllocator(
        [_sleeve("a"), _sleeve("b")],
        weight_method={"a": 0.5, "b": 0.5},
        schedule=None,
        drift_threshold=0.05,
        rate=0,
        slippage=0,
    )
    a_result = _result("a")
    b_result = _result("b")
    a_result.daily_pnl.iloc[0] = 100
    b_result.daily_pnl.iloc[:] = 0
    result = drift.replay({"a": a_result, "b": b_result}, bars)
    assert result["rebalanced"].iloc[0]
    assert result["rebalanced"].iloc[1]


def test_missing_close_carries_previous_price() -> None:
    bars = _bars()
    result = _result("only")
    result.daily_pnl.iloc[:] = [1.0, 0.0, 2.0]
    missing_middle = [bar for bar in bars if bar.datetime.day != 2]
    allocator = PortfolioAllocator(
        [_sleeve("only")],
        weight_method={"only": 1},
        schedule=None,
        rate=0,
        slippage=0,
    )

    replayed = allocator.replay({"only": result}, missing_middle)

    np.testing.assert_allclose(replayed["net_pnl"], [1, 0, 2], atol=1e-12)


def test_missing_open_rebalance_is_filled_on_next_open_and_netted() -> None:
    bars = _bars()
    bars[0].close_price = 110
    bars[1].open_price = np.nan
    bars[1].close_price = 110
    bars[2].open_price = 120
    bars[2].close_price = 130
    result = _result("only")
    result.daily_pnl.iloc[:] = 0.0
    result.trades = pd.DataFrame(
        [
            {
                "datetime": bars[0].datetime,
                "vt_symbol": bars[0].vt_symbol,
                "signed_qty": 1.0,
                "price": 100.0,
            },
            {
                "datetime": bars[2].datetime,
                "vt_symbol": bars[2].vt_symbol,
                "signed_qty": -1.0,
                "price": 120.0,
            },
        ]
    )
    allocator = PortfolioAllocator(
        [_sleeve("only")],
        weight_method={"only": 1},
        schedule="D",
        rate=0,
        slippage=0,
    )

    replayed = allocator.replay({"only": result}, bars)

    np.testing.assert_allclose(replayed["deferred_rebalance_qty"], [0, 0.1, 0])
    np.testing.assert_allclose(replayed["net_pnl"], [10, 0, 10])
    np.testing.assert_allclose(replayed["equity"], [110, 110, 120])


def test_missing_open_forever_leaves_rebalance_pending() -> None:
    bars = _bars()
    for bar in bars:
        bar.open_price = np.nan
        bar.close_price = 110
    result = _result("only")
    result.daily_pnl.iloc[:] = 0.0
    result.trades = result.trades.iloc[:1].copy()
    allocator = PortfolioAllocator(
        [_sleeve("only")],
        weight_method={"only": 1},
        schedule="D",
        rate=0,
        slippage=0,
    )

    replayed = allocator.replay({"only": result}, bars)

    np.testing.assert_allclose(replayed["deferred_rebalance_qty"], [0, 0.1, 0.1])
    np.testing.assert_allclose(replayed["net_pnl"], [10, 0, 0])


def _double_ma_bars(count: int = 300) -> list[BarData]:
    start = datetime(2022, 1, 1)
    bars = []
    previous = 100.0
    for index in range(count):
        close = 100 + 10 * np.sin(index * 0.23) + index * 0.03
        bars.append(
            BarData(
                symbol="BTCUSDT",
                exchange=Exchange.GLOBAL,
                datetime=start + timedelta(days=index),
                interval=Interval.DAILY,
                open_price=previous,
                high_price=max(previous, close) + 1,
                low_price=min(previous, close) - 1,
                close_price=close,
                volume=100,
                turnover=close * 100,
                open_interest=0,
                gateway_name="TEST",
            )
        )
        previous = close
    return bars


def test_real_cta_sleeve_replay_matches_daily_pnl_after_costs() -> None:
    bars = _double_ma_bars()
    rate = 0.001
    slippage = 0.02
    engine = CtaBacktestingEngine()
    engine.set_parameters(
        vt_symbol=bars[0].vt_symbol,
        interval=Interval.DAILY,
        start=bars[0].datetime,
        end=bars[-1].datetime,
        rate=rate,
        slippage=slippage,
        size=1,
        pricetick=0.01,
        capital=1_000_000,
    )
    engine.add_strategy(DoubleMaStrategy, {})
    engine.set_history(bars)
    engine.run_backtesting()
    daily = engine.calculate_result()
    assert engine.trades

    sleeve = Sleeve(
        name="double_ma",
        kind="cta",
        strategy_class=DoubleMaStrategy,
        setting={},
        symbols=[bars[0].vt_symbol],
        base_capital=1_000_000,
        engine_parameters={
            "rate": rate,
            "slippage": slippage,
            "size": 1,
            "pricetick": 0.01,
            "interval": Interval.DAILY,
        },
    )
    allocator = PortfolioAllocator(
        [sleeve],
        weight_method={"double_ma": 1},
        schedule=None,
        rate=rate,
        slippage=slippage,
    )

    replayed = allocator.run(bars)

    np.testing.assert_allclose(
        replayed["net_pnl"].to_numpy(),
        daily["net_pnl"].to_numpy(),
        atol=1e-9,
    )
    assert replayed["equity"].iloc[-1] == pytest.approx(
        1_000_000 + daily["net_pnl"].sum(),
        abs=1e-9,
    )


def test_allocator_replay_large_synthetic_smoke() -> None:
    n_days = 1_000
    n_symbols = 50
    total_trades = 200_000
    start = datetime(2020, 1, 1)
    dates = [(start + timedelta(days=index)).date() for index in range(n_days)]
    symbols = [f"S{index:02}.GLOBAL" for index in range(n_symbols)]
    bars = []
    for day_index in range(n_days):
        for symbol_index, symbol in enumerate(symbols):
            price = 100 + symbol_index * 0.1 + day_index * 0.001
            bars.append(
                BarData(
                    symbol=symbol.split(".")[0],
                    exchange=Exchange.GLOBAL,
                    datetime=start + timedelta(days=day_index),
                    interval=Interval.DAILY,
                    open_price=price,
                    high_price=price + 0.02,
                    low_price=price - 0.02,
                    close_price=price + 0.01,
                    volume=1_000,
                    turnover=price * 1_000,
                    open_interest=0,
                    gateway_name="TEST",
                )
            )

    sleeve_results = {}
    datetime_values = np.asarray(dates, dtype="datetime64[ns]")
    symbol_values = np.asarray(symbols)
    for sleeve_index, name in enumerate(["a", "b", "c"]):
        trade_count = total_trades // 3 + (sleeve_index < total_trades % 3)
        indexes = np.arange(trade_count)
        day_indexes = indexes % n_days
        symbol_indexes = (indexes // n_days) % n_symbols
        prices = 100 + symbol_indexes * 0.1 + day_indexes * 0.001
        trades = pd.DataFrame(
            {
                "datetime": pd.to_datetime(datetime_values[day_indexes]),
                "vt_symbol": symbol_values[symbol_indexes],
                "signed_qty": np.full(trade_count, 0.001),
                "price": prices,
            }
        )
        sleeve_results[name] = SleeveResult(
            trades=trades,
            daily_pnl=pd.Series(np.full(n_days, 0.1), index=dates),
            daily_positions=pd.DataFrame(),
        )

    sleeves = [_sleeve(name, 100_000) for name in ["a", "b", "c"]]
    allocator = PortfolioAllocator(
        sleeves,
        weight_method="equal",
        schedule="M",
        rate=0.0005,
        slippage=0.001,
    )

    started = time.perf_counter()
    result = allocator.replay(sleeve_results, bars)
    elapsed = time.perf_counter() - started

    assert len(result) == n_days
    assert np.isfinite(result["equity"].iloc[-1])
    print(
        f"allocator smoke: 3 sleeves × 50 symbols × 1000 days × "
        f"{total_trades:,} fills in {elapsed:.3f}s"
    )


def test_inverse_vol_weights_include_sleeve_funding_overlays() -> None:
    dates = [day.date() for day in pd.date_range("2024-01-01", periods=23, freq="D")]
    sleeves = [_sleeve("funded"), _sleeve("plain")]
    sleeves[1].symbols = ["ETHUSDT.GLOBAL"]
    empty_trades = pd.DataFrame(
        columns=["datetime", "vt_symbol", "signed_qty", "price"]
    )
    results = {
        "funded": SleeveResult(
            trades=empty_trades,
            daily_pnl=pd.Series(0.0, index=dates),
            daily_positions=pd.DataFrame(),
            daily_funding=pd.Series([-10.0], index=[dates[5]]),
        ),
        "plain": SleeveResult(
            trades=empty_trades,
            daily_pnl=pd.Series(0.0, index=dates),
            daily_positions=pd.DataFrame(),
        ),
    }
    bars = [
        BarData(
            symbol=symbol,
            exchange=Exchange.GLOBAL,
            datetime=datetime.combine(day, datetime.min.time()),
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
        for symbol in ("BTCUSDT", "ETHUSDT")
        for day in dates
    ]
    allocator = PortfolioAllocator(
        sleeves,
        weight_method="inverse_vol",
        schedule=None,
        rate=0,
        slippage=0,
    )

    result = allocator.replay(results, bars)

    assert result["funded_target_weight"].iloc[21] > result["plain_target_weight"].iloc[21]
