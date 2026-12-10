import cProfile
import io
import json
import time
from copy import deepcopy
from datetime import datetime, timedelta
from pstats import Stats
from statistics import median
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
from vnpy.alpha import AlphaLab
from vnpy.alpha.strategy import backtesting as alpha_backtesting
from vnpy.alpha.strategy.backtesting import BacktestingEngine as OriginalAlphaEngine
from vnpy.alpha.strategy.strategies.equity_demo_strategy import EquityDemoStrategy
from vnpy.trader.constant import Direction, Exchange, Interval, Offset, Status
from vnpy.trader.object import BarData, OrderData
from vnpy.trader.utility import round_to
from vnpy_ctastrategy import backtesting as cta_backtesting
from vnpy_ctastrategy.backtesting import BacktestingEngine as OriginalCtaEngine
from vnpy_ctastrategy.base import BacktestingMode
from vnpy_ctastrategy.strategies.atr_rsi_strategy import AtrRsiStrategy
from vnpy_ctastrategy.strategies.boll_channel_strategy import BollChannelStrategy
from vnpy_ctastrategy.strategies.double_ma_strategy import DoubleMaStrategy
from vnpy_ctastrategy.strategies.turtle_signal_strategy import TurtleSignalStrategy
from vnpy_ctastrategy.template import CtaTemplate
from vnpy_nt import _core
from vnpy_nt.alpha import BacktestingEngine as RustAlphaEngine
from vnpy_nt.cta import BacktestingEngine as RustCtaEngine

EXCHANGE = getattr(Exchange, "BINANCE", Exchange.GLOBAL)


@pytest.fixture(scope="module")
def cta_bars() -> list[BarData]:
    rng = np.random.default_rng(912)
    start = datetime(2020, 1, 1)
    returns = rng.normal(0.00002, 0.0015, size=20_000)
    closes = 100 * np.exp(np.cumsum(returns))
    bars = []
    previous = 100.0
    for index, close in enumerate(closes):
        open_price = round(previous, 2)
        close_price = round(float(close), 2)
        high = round(max(open_price, close_price) * (1 + rng.uniform(0, 0.002)), 2)
        low = round(min(open_price, close_price) * (1 - rng.uniform(0, 0.002)), 2)
        bars.append(
            BarData(
                symbol="BTCUSDT",
                exchange=EXCHANGE,
                datetime=start + timedelta(minutes=index),
                interval=Interval.MINUTE,
                open_price=open_price,
                high_price=high,
                low_price=low,
                close_price=close_price,
                volume=10,
                turnover=close_price * 10,
                open_interest=0,
                gateway_name="TEST",
            )
        )
        previous = float(close)
    return bars


def _assert_trades_equal(left, right) -> None:
    assert len(left) == len(right)
    for expected, actual in zip(left, right, strict=True):
        assert expected.datetime == actual.datetime
        assert expected.orderid == actual.orderid
        assert expected.tradeid == actual.tradeid
        assert expected.direction == actual.direction
        assert expected.offset == actual.offset
        assert actual.price == pytest.approx(expected.price, abs=1e-9)
        assert actual.volume == pytest.approx(expected.volume, abs=1e-9)


def _assert_statistics_equal(expected: dict, actual: dict) -> None:
    assert expected.keys() == actual.keys()
    for key, value in expected.items():
        if isinstance(value, (int, float)) and np.isfinite(value):
            assert actual[key] == pytest.approx(value, abs=1e-9), key
        else:
            assert actual[key] == value, key


class BatchRustCtaEngine(RustCtaEngine):
    def _match_limit_orders(self, orders) -> dict[int, float]:
        if self.mode == BacktestingMode.BAR:
            bar_low = self.bar.low_price
            bar_high = self.bar.high_price
            bar_open = self.bar.open_price
            tick_prices = None
        else:
            bar_low = None
            bar_high = None
            bar_open = None
            tick_prices = [
                self.tick.ask_price_1
                if order.direction == Direction.LONG
                else self.tick.bid_price_1
                for order in orders
            ]

        for order in orders:
            if self.lot_size:
                order.volume = _core.round_quantity(order.volume, self.lot_size)
        return dict(
            _core.match_cta_limit_batch(
                [order.direction == Direction.LONG for order in orders],
                [order.price for order in orders],
                bar_low,
                bar_high,
                bar_open,
                tick_prices,
                self.pricetick,
            )
        )

    def _match_stop_orders(self, orders) -> dict[int, float]:
        if self.mode == BacktestingMode.BAR:
            bar_low = self.bar.low_price
            bar_high = self.bar.high_price
            bar_open = self.bar.open_price
            tick_prices = None
        else:
            bar_low = None
            bar_high = None
            bar_open = None
            tick_prices = [self.tick.last_price for _ in orders]

        for order in orders:
            if self.lot_size:
                order.volume = _core.round_quantity(order.volume, self.lot_size)
        return dict(
            _core.match_cta_stop_batch(
                [order.direction == Direction.LONG for order in orders],
                [order.price for order in orders],
                bar_low,
                bar_high,
                bar_open,
                tick_prices,
                self.pricetick,
            )
        )


@pytest.mark.parametrize(
    "strategy_class",
    [AtrRsiStrategy, BollChannelStrategy, DoubleMaStrategy, TurtleSignalStrategy],
)
def test_cta_engines_have_trade_and_daily_result_parity(
    strategy_class,
    cta_bars: list[BarData],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cta_backtesting, "load_bar_data", lambda *args, **kwargs: [])
    common = {
        "vt_symbol": "BTCUSDT.GLOBAL",
        "interval": Interval.MINUTE,
        "start": cta_bars[0].datetime,
        "rate": 0.0005,
        "slippage": 0.01,
        "size": 1,
        "pricetick": 0.01,
        "capital": 1_000_000,
        "end": cta_bars[-1].datetime,
    }
    original_times = []
    per_order_times = []
    batch_times = []
    engine_classes = (OriginalCtaEngine, RustCtaEngine, BatchRustCtaEngine)
    for iteration in range(3):
        outputs = {}
        run_order = engine_classes[iteration:] + engine_classes[:iteration]
        for engine_class in run_order:
            engine = engine_class()
            engine.set_parameters(**common)
            engine.add_strategy(strategy_class, {})
            if isinstance(engine, RustCtaEngine):
                engine.set_history(cta_bars)
            else:
                engine.history_data = cta_bars.copy()
            started = time.perf_counter()
            engine.run_backtesting()
            daily = engine.calculate_result()
            elapsed = time.perf_counter() - started
            statistics = engine.calculate_statistics(output=False)
            outputs[engine_class] = (engine, daily, statistics, elapsed)

        original = outputs[OriginalCtaEngine]
        per_order = outputs[RustCtaEngine]
        batch = outputs[BatchRustCtaEngine]
        assert original[0].trades
        for candidate in (per_order, batch):
            _assert_trades_equal(
                list(original[0].trades.values()),
                list(candidate[0].trades.values()),
            )
            pd.testing.assert_frame_equal(
                original[1],
                candidate[1],
                check_exact=False,
                check_dtype=False,
                rtol=0,
                atol=1e-9,
            )
            _assert_statistics_equal(original[2], candidate[2])
        original_times.append(original[3])
        per_order_times.append(per_order[3])
        batch_times.append(batch[3])

    print(
        f"{strategy_class.__name__} (median of 3): "
        f"original={median(original_times):.3f}s "
        f"per-order={median(per_order_times):.3f}s "
        f"batch={median(batch_times):.3f}s "
        f"per-order/original={median(per_order_times) / median(original_times):.3f}x "
        f"batch/original={median(batch_times) / median(original_times):.3f}x"
    )
    if median(batch_times) > median(original_times):
        engine = BatchRustCtaEngine()
        engine.set_parameters(**common)
        engine.add_strategy(strategy_class, {})
        engine.set_history(cta_bars)
        profiler = cProfile.Profile()
        profiler.enable()
        engine.run_backtesting()
        engine.calculate_result()
        profiler.disable()
        stream = io.StringIO()
        Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(15)
        print(f"{strategy_class.__name__} Rust cProfile top 15:\n{stream.getvalue()}")


@pytest.mark.parametrize("set_history_first", [False, True])
def test_cta_history_window_excludes_out_of_range_fills(
    cta_bars: list[BarData],
    set_history_first: bool,
) -> None:
    class WindowOrderStrategy(CtaTemplate):
        parameters = ["trigger"]

        def on_init(self) -> None:
            pass

        def on_bar(self, bar: BarData) -> None:
            if bar.datetime == self.trigger:
                self.buy(bar.close_price, 1)

    bars = deepcopy([cta_bars[0], cta_bars[1_440], cta_bars[2_880]])
    bars[1].close_price = 100
    bars[2].open_price = 99
    bars[2].low_price = 98
    bars[2].high_price = 101
    bars[2].close_price = 100
    engine = RustCtaEngine()
    if set_history_first:
        engine.set_history(bars)
    start = pd.Timestamp(bars[1].datetime, tz="UTC")
    engine.set_parameters(
        vt_symbol=bars[0].vt_symbol,
        interval=Interval.MINUTE,
        start=start,
        end=start,
        rate=0,
        slippage=0,
        size=1,
        pricetick=0.01,
        capital=1_000,
    )
    engine.add_strategy(WindowOrderStrategy, {"trigger": bars[1].datetime})
    if not set_history_first:
        engine.set_history(bars)

    engine.run_backtesting()

    assert [bar.datetime for bar in engine.history_data] == [bars[1].datetime]
    assert not engine.trades


@pytest.mark.parametrize("set_history_first", [False, True])
def test_cta_load_bar_uses_pre_start_history_for_warmup(
    set_history_first: bool,
) -> None:
    class WarmupStrategy(CtaTemplate):
        parameters = ["trigger"]

        def on_init(self) -> None:
            self.warmup_bars = []
            self.load_bar(3, Interval.DAILY, self.warmup_bars.append)

        def on_bar(self, bar: BarData) -> None:
            if bar.datetime == self.trigger:
                self.buy(bar.close_price, 1)

    first_day = datetime(2024, 1, 1)
    bars = [
        BarData(
            symbol="BTCUSDT",
            exchange=EXCHANGE,
            datetime=first_day + timedelta(days=index),
            interval=Interval.DAILY,
            open_price=100,
            high_price=101,
            low_price=99,
            close_price=100,
            volume=10,
            turnover=1_000,
            open_interest=0,
            gateway_name="TEST",
        )
        for index in range(8)
    ]
    start = pd.Timestamp(bars[4].datetime, tz="UTC")
    engine = RustCtaEngine()
    if set_history_first:
        engine.set_history(bars)
    engine.set_parameters(
        vt_symbol=bars[0].vt_symbol,
        interval=Interval.DAILY,
        start=start,
        end=bars[6].datetime,
        rate=0,
        slippage=0,
        size=1,
        pricetick=0,
        capital=1_000,
    )
    engine.add_strategy(WarmupStrategy, {"trigger": bars[4].datetime})
    if not set_history_first:
        engine.set_history(bars)

    engine.run_backtesting()

    assert engine.strategy.warmup_bars == bars[1:4]
    assert engine.history_data == bars[4:7]
    assert engine.trades
    assert all(trade.datetime >= bars[4].datetime for trade in engine.trades.values())


def test_zero_tick_cta_backtest_matches_vnpy_without_price_rounding(
    cta_bars: list[BarData],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bars = cta_bars[:2_000]
    monkeypatch.setattr(cta_backtesting, "load_bar_data", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        cta_backtesting,
        "round_to",
        lambda value, tick: value if tick <= 0 else round_to(value, tick),
    )
    common = {
        "vt_symbol": "BTCUSDT.GLOBAL",
        "interval": Interval.MINUTE,
        "start": bars[0].datetime,
        "end": bars[-1].datetime,
        "rate": 0.0005,
        "slippage": 0.01,
        "size": 1,
        "pricetick": 0,
        "capital": 1_000_000,
    }
    outputs = []
    for engine_class in (OriginalCtaEngine, RustCtaEngine):
        engine = engine_class()
        engine.set_parameters(**common)
        engine.add_strategy(DoubleMaStrategy, {})
        if isinstance(engine, RustCtaEngine):
            engine.set_history(bars)
        else:
            engine.history_data = bars.copy()
        engine.run_backtesting()
        outputs.append((engine, engine.calculate_result()))

    original, rust = outputs
    assert original[0].trades
    _assert_trades_equal(
        list(original[0].trades.values()),
        list(rust[0].trades.values()),
    )
    pd.testing.assert_frame_equal(
        original[1],
        rust[1],
        check_exact=False,
        check_dtype=False,
        rtol=0,
        atol=1e-9,
    )


def test_cta_tick_mode_batch_uses_tick_side_prices() -> None:
    orders = [
        SimpleNamespace(direction=Direction.LONG, price=100.0, volume=1.0),
        SimpleNamespace(direction=Direction.SHORT, price=100.0, volume=1.0),
    ]
    stop_orders = [
        SimpleNamespace(direction=Direction.LONG, price=101.0, volume=1.0),
        SimpleNamespace(direction=Direction.SHORT, price=103.0, volume=1.0),
    ]

    for engine_class in (RustCtaEngine, BatchRustCtaEngine):
        engine = engine_class()
        engine.mode = BacktestingMode.TICK
        engine.pricetick = 0.01
        engine.tick = SimpleNamespace(
            ask_price_1=99.0,
            bid_price_1=101.0,
            last_price=102.0,
        )
        assert engine._match_limit_orders(orders) == {0: 99.0, 1: 101.0}
        assert engine._match_stop_orders(stop_orders) == {0: 102.0, 1: 102.0}


def test_cta_zero_tick_order_submission_skips_vnpy_round_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = RustCtaEngine()
    dt = datetime(2024, 1, 1)
    engine.set_parameters(
        vt_symbol="BTCUSDT.GLOBAL",
        interval=Interval.MINUTE,
        start=dt,
        end=dt + timedelta(days=1),
        rate=0,
        slippage=0,
        size=1,
        pricetick=0,
        capital=1_000_000,
    )
    engine.datetime = dt
    engine.strategy = SimpleNamespace(strategy_name="zero_tick")
    monkeypatch.setattr(
        cta_backtesting,
        "round_to",
        lambda *_: pytest.fail("zero-tick CTA order submission must not quantize"),
    )

    order_ids = engine.send_order(
        engine.strategy,
        Direction.LONG,
        Offset.OPEN,
        100.123456789,
        1,
        False,
        False,
        False,
    )

    assert engine.limit_orders[order_ids[0]].price == 100.123456789


def _alpha_fixture(
    tmp_path,
    n_symbols: int = 30,
    n_days: int = 500,
    pricetick: float = 0.01,
) -> tuple[AlphaLab, list[BarData], pl.DataFrame]:
    symbols = [f"COIN{index:02}USDT.{EXCHANGE.value}" for index in range(n_symbols)]
    rng = np.random.default_rng(27)
    bars = []
    signal_rows = []
    start = datetime(2020, 1, 1)
    closes = np.full(n_symbols, 100.0)
    for day in range(n_days):
        dt = start + timedelta(days=day)
        returns = rng.normal(0.0003, 0.02, size=30)
        for symbol_index, symbol in enumerate(symbols):
            open_price = round(float(closes[symbol_index]), 2)
            close = max(1.0, open_price * (1 + returns[symbol_index]))
            close_price = round(close, 2)
            bars.append(
                BarData(
                    symbol=symbol.split(".")[0],
                    exchange=EXCHANGE,
                    datetime=dt,
                    interval=Interval.DAILY,
                    open_price=open_price,
                    high_price=round(max(open_price, close_price) * 1.01, 2),
                    low_price=round(min(open_price, close_price) * 0.99, 2),
                    close_price=close_price,
                    volume=10_000,
                    turnover=close_price * 10_000,
                    open_interest=0,
                    gateway_name="TEST",
                )
            )
            signal_rows.append(
                {"datetime": dt, "vt_symbol": symbol, "signal": 30 - symbol_index}
            )
            closes[symbol_index] = close_price
    lab = AlphaLab(str(tmp_path / "lab"))
    lab.contract_path.write_text(
        json.dumps(
            {
                symbol: {
                    "long_rate": 0.0005,
                    "short_rate": 0.0005,
                    "size": 1,
                    "pricetick": pricetick,
                }
                for symbol in symbols
            }
        ),
        encoding="utf-8",
    )
    return lab, bars, pl.DataFrame(signal_rows)


def test_alpha_engines_have_trade_and_daily_result_parity(tmp_path) -> None:
    lab, bars, signals = _alpha_fixture(tmp_path)
    symbols = sorted({bar.vt_symbol for bar in bars})
    outputs = []
    for engine_class in (OriginalAlphaEngine, RustAlphaEngine):
        engine = (
            RustAlphaEngine(lab, price_limit=0.1)
            if engine_class is RustAlphaEngine
            else engine_class(lab)
        )
        engine.set_parameters(
            vt_symbols=symbols,
            interval=Interval.DAILY,
            start=bars[0].datetime,
            end=bars[-1].datetime,
            capital=1_000_000,
        )
        engine.add_strategy(EquityDemoStrategy, {}, signals)
        if isinstance(engine, RustAlphaEngine):
            engine.set_history(bars)
        else:
            engine.history_data = {
                (bar.datetime, bar.vt_symbol): bar for bar in bars
            }
            engine.dts = {bar.datetime for bar in bars}
        started = time.perf_counter()
        engine.run_backtesting()
        daily = engine.calculate_result()
        elapsed = time.perf_counter() - started
        statistics = engine.calculate_statistics()
        outputs.append((engine, daily, statistics, elapsed))

    original, rust = outputs
    _assert_trades_equal(
        list(original[0].trades.values()),
        list(rust[0].trades.values()),
    )
    assert original[0].trades
    assert original[1] is not None
    assert rust[1] is not None
    rust_daily = rust[1].to_pandas()
    assert rust_daily["delist_cost"].sum() == 0
    pd.testing.assert_frame_equal(
        original[1].to_pandas(),
        rust_daily.drop(columns="delist_cost"),
        check_exact=False,
        rtol=0,
        atol=1e-9,
    )
    _assert_statistics_equal(original[2], rust[2])
    print(
        f"Alpha: original={original[3]:.3f}s rust={rust[3]:.3f}s "
        f"speedup={original[3] / rust[3]:.3f}x"
    )


def test_alpha_history_window_excludes_out_of_range_fills(tmp_path) -> None:
    lab, bars, signals = _alpha_fixture(tmp_path, n_symbols=3, n_days=4)
    target_day = bars[3].datetime
    engine = RustAlphaEngine(lab)
    engine.set_history(bars)
    start = pd.Timestamp(target_day, tz="UTC")
    engine.set_parameters(
        vt_symbols=sorted({bar.vt_symbol for bar in bars}),
        interval=Interval.DAILY,
        start=start,
        end=start,
        capital=1_000_000,
    )
    engine.add_strategy(EquityDemoStrategy, {}, signals)

    engine.run_backtesting()

    assert {bar.datetime for bar in engine.history_data.values()} == {target_day}
    assert not engine.trades


def test_zero_tick_alpha_backtest_matches_vnpy_without_price_rounding(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab, bars, signals = _alpha_fixture(
        tmp_path,
        n_symbols=3,
        n_days=60,
        pricetick=0,
    )
    monkeypatch.setattr(
        alpha_backtesting,
        "round_to",
        lambda value, tick: value if tick <= 0 else round_to(value, tick),
    )
    symbols = sorted({bar.vt_symbol for bar in bars})
    outputs = []
    for engine_class in (OriginalAlphaEngine, RustAlphaEngine):
        engine = engine_class(lab)
        engine.set_parameters(
            vt_symbols=symbols,
            interval=Interval.DAILY,
            start=bars[0].datetime,
            end=bars[-1].datetime,
            capital=1_000_000,
        )
        engine.add_strategy(EquityDemoStrategy, {}, signals)
        if isinstance(engine, RustAlphaEngine):
            engine.set_history(bars)
        else:
            engine.history_data = {(bar.datetime, bar.vt_symbol): bar for bar in bars}
            engine.dts = {bar.datetime for bar in bars}
        engine.run_backtesting()
        outputs.append((engine, engine.calculate_result()))

    original, rust = outputs
    assert original[0].trades
    _assert_trades_equal(
        list(original[0].trades.values()),
        list(rust[0].trades.values()),
    )
    assert original[1] is not None
    assert rust[1] is not None
    rust_daily = rust[1].to_pandas()
    assert rust_daily["delist_cost"].sum() == 0
    pd.testing.assert_frame_equal(
        original[1].to_pandas(),
        rust_daily.drop(columns="delist_cost"),
        check_exact=False,
        rtol=0,
        atol=1e-9,
    )


def test_alpha_zero_tick_order_submission_skips_vnpy_round_to(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab, bars, _ = _alpha_fixture(tmp_path, n_symbols=1, n_days=2, pricetick=0)
    symbol = bars[0].vt_symbol
    engine = RustAlphaEngine(lab)
    engine.set_parameters(
        vt_symbols=[symbol],
        interval=Interval.DAILY,
        start=bars[0].datetime,
        end=bars[-1].datetime,
    )
    engine.datetime = bars[0].datetime
    monkeypatch.setattr(
        alpha_backtesting,
        "round_to",
        lambda *_: pytest.fail("zero-tick alpha order submission must not quantize"),
    )

    order_ids = engine.send_order(
        None,
        symbol,
        Direction.LONG,
        Offset.OPEN,
        100.123456789,
        1,
    )

    assert engine.limit_orders[order_ids[0]].price == 100.123456789


def test_alpha_engine_default_has_no_crypto_price_limit(tmp_path) -> None:
    lab, bars, _ = _alpha_fixture(tmp_path, n_symbols=1, n_days=2)
    symbol = bars[0].vt_symbol
    bar = BarData(
        symbol="COIN00USDT",
        exchange=EXCHANGE,
        datetime=bars[1].datetime,
        interval=Interval.DAILY,
        open_price=115,
        high_price=116,
        low_price=115,
        close_price=115.5,
        volume=100,
        turnover=11_550,
        open_interest=0,
        gateway_name="TEST",
    )
    engine = RustAlphaEngine(lab)
    engine.set_parameters(
        vt_symbols=[symbol],
        interval=Interval.DAILY,
        start=bars[0].datetime,
        end=bar.datetime,
        capital=1_000_000,
    )
    engine.pre_closes[symbol] = 100
    engine.bars[symbol] = bar
    engine.history_data[(bar.datetime, symbol)] = bar
    engine.datetime = bar.datetime
    engine.strategy = SimpleNamespace(
        update_order=lambda order: None,
        update_trade=lambda trade: None,
    )
    order = OrderData(
        symbol="COIN00USDT",
        exchange=EXCHANGE,
        orderid="1",
        direction=Direction.LONG,
        offset=Offset.OPEN,
        price=115,
        volume=1,
        status=Status.SUBMITTING,
        datetime=bar.datetime,
        gateway_name=engine.gateway_name,
    )
    engine.active_limit_orders[order.vt_orderid] = order
    engine.limit_orders[order.vt_orderid] = order

    assert engine.price_limit is None
    engine.cross_order()

    assert len(engine.trades) == 1
    assert next(iter(engine.trades.values())).price == 115
