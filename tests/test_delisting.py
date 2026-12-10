import json
from datetime import datetime, timedelta

import polars as pl
import pytest
from vnpy.alpha import AlphaLab
from vnpy.alpha.strategy.template import AlphaStrategy
from vnpy.trader.constant import Direction, Exchange, Interval, Offset
from vnpy.trader.object import BarData, TradeData
from vnpy_nt.alpha import BacktestingEngine
from vnpy_nt.data import to_alpha_lab

A_SYMBOL = "AUSDT.GLOBAL"
B_SYMBOL = "BUSDT.GLOBAL"
START = datetime(2024, 1, 1)


def _bars(*, stop_a: bool = True, gap_a: int | None = None) -> list[BarData]:
    bars = []
    for day in range(8):
        for vt_symbol, symbol in ((A_SYMBOL, "AUSDT"), (B_SYMBOL, "BUSDT")):
            if vt_symbol == A_SYMBOL and stop_a and day > 4:
                continue
            if vt_symbol == A_SYMBOL and day == gap_a:
                continue
            bars.append(
                BarData(
                    symbol=symbol,
                    exchange=Exchange.GLOBAL,
                    datetime=START + timedelta(days=day),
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
    return bars


def _lab(tmp_path) -> AlphaLab:
    lab = AlphaLab(str(tmp_path / "lab"))
    lab.contract_path.write_text(
        json.dumps(
            {
                symbol: {
                    "long_rate": 0.0,
                    "short_rate": 0.0,
                    "size": 1.0,
                    "pricetick": 0.01,
                }
                for symbol in (A_SYMBOL, B_SYMBOL)
            }
        ),
        encoding="utf-8",
    )
    return lab


class HoldAlphaPosition(AlphaStrategy):
    side = 1
    open_datetime = START
    close_after = None

    def on_init(self) -> None:
        self.open_sent = False
        self.close_attempted = False
        self.cash_after_open = None

    def on_bars(self, bars: dict[str, BarData]) -> None:
        dt = self.strategy_engine.datetime
        if dt == self.open_datetime and not self.open_sent:
            direction = Direction.LONG if self.side > 0 else Direction.SHORT
            price = 110 if self.side > 0 else 90
            self.send_order(
                A_SYMBOL,
                direction,
                Offset.OPEN,
                price,
                10,
            )
            self.open_sent = True

        position = self.pos_data.get(A_SYMBOL, 0.0)
        if position and self.cash_after_open is None:
            self.cash_after_open = self.strategy_engine.cash

        if (
            self.close_after is not None
            and dt > self.close_after
            and position
            and not self.close_attempted
        ):
            direction = Direction.SHORT if position > 0 else Direction.LONG
            price = 90 if position > 0 else 110
            self.send_order(
                A_SYMBOL,
                direction,
                Offset.CLOSE,
                price,
                abs(position),
            )
            self.close_attempted = True

    def on_trade(self, trade: TradeData) -> None:
        pass


def _run(
    tmp_path,
    bars: list[BarData],
    *,
    side: int = 1,
    close_after: datetime | None = None,
    delist_penalty: float = 0.0,
    unsealed_last_bars: dict[str, datetime] | None = None,
) -> tuple[BacktestingEngine, pl.DataFrame | None]:
    engine = BacktestingEngine(
        _lab(tmp_path),
        delist_penalty=delist_penalty,
        unsealed_last_bars=unsealed_last_bars,
    )
    engine.set_parameters(
        vt_symbols=[A_SYMBOL, B_SYMBOL],
        interval=Interval.DAILY,
        start=START,
        end=START + timedelta(days=7),
        capital=1_000,
    )
    engine.add_strategy(
        HoldAlphaPosition,
        {
            "side": side,
            "open_datetime": START,
            "close_after": close_after,
        },
        pl.DataFrame(),
    )
    engine.set_history(bars)
    engine.run_backtesting()
    return engine, engine.calculate_result()


@pytest.mark.parametrize("side", [1, -1], ids=["long", "short"])
def test_delisting_penalty_applies_symmetrically_and_freezes_position(
    tmp_path,
    side: int,
) -> None:
    bars = _bars()
    last_a = START + timedelta(days=4)

    engine, daily = _run(
        tmp_path,
        bars,
        side=side,
        close_after=last_a,
        delist_penalty=0.1,
    )

    assert daily is not None
    assert engine.strategy.close_attempted
    assert engine.delist_paid == pytest.approx(100)
    assert engine.delisted == {A_SYMBOL: last_a}
    assert daily["delist_cost"].sum() == pytest.approx(100)
    assert engine.cash + engine.get_holding_value() == pytest.approx(900)
    assert all(
        trade.vt_symbol != A_SYMBOL or trade.datetime <= last_a
        for trade in engine.trades.values()
    )


def test_unsealed_last_bar_avoids_delisting_penalty(tmp_path) -> None:
    bars = _bars()
    last_a = START + timedelta(days=4)
    window_end = START + timedelta(days=7)

    engine, daily = _run(
        tmp_path,
        bars,
        close_after=last_a,
        delist_penalty=0.1,
        unsealed_last_bars={A_SYMBOL: window_end},
    )

    assert daily is not None
    assert engine.delist_paid == 0
    assert engine.delisted == {}
    assert daily["delist_cost"].sum() == 0
    assert engine.cash + engine.get_holding_value() == pytest.approx(1_000)


def test_input_history_after_window_end_prevents_false_delisting(tmp_path) -> None:
    window_end = START + timedelta(days=7)
    bars = [
        bar
        for bar in _bars(stop_a=False)
        if not (bar.vt_symbol == A_SYMBOL and bar.datetime == window_end)
    ]
    bars.append(
        BarData(
            symbol="AUSDT",
            exchange=Exchange.GLOBAL,
            datetime=START + timedelta(days=8),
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

    engine, daily = _run(tmp_path, bars, delist_penalty=0.1)

    assert daily is not None
    assert engine.delisted == {}
    assert engine.delist_paid == 0
    assert daily["delist_cost"].sum() == 0
    assert engine.cash + engine.get_holding_value() == pytest.approx(1_000)


def test_alpha_lab_loaded_history_builds_delisting_schedule(tmp_path) -> None:
    bars = _bars()
    lab = _lab(tmp_path)
    to_alpha_lab(lab, bars)
    last_a = START + timedelta(days=4)
    engine = BacktestingEngine(lab, delist_penalty=0.1)
    engine.set_parameters(
        vt_symbols=[A_SYMBOL, B_SYMBOL],
        interval=Interval.DAILY,
        start=START,
        end=START + timedelta(days=7),
        capital=1_000,
    )
    engine.add_strategy(
        HoldAlphaPosition,
        {
            "side": 1,
            "open_datetime": START,
            "close_after": last_a,
        },
        pl.DataFrame(),
    )

    engine.load_data()
    assert engine.delist_times == {A_SYMBOL: last_a}
    engine.run_backtesting()
    daily = engine.calculate_result()

    assert daily is not None
    assert engine.delist_paid == pytest.approx(100)
    assert engine.delisted == {A_SYMBOL: last_a}
    assert daily["delist_cost"].sum() == pytest.approx(100)
    assert engine.cash + engine.get_holding_value() == pytest.approx(900)


def test_pending_order_waits_for_next_real_bar_after_gap(tmp_path) -> None:
    gap_day = START + timedelta(days=1)
    next_real_day = START + timedelta(days=2)

    engine, _ = _run(tmp_path, _bars(stop_a=False, gap_a=1))

    a_trades = [
        trade
        for trade in engine.trades.values()
        if trade.vt_symbol == A_SYMBOL
    ]
    assert len(a_trades) == 1
    assert a_trades[0].datetime == next_real_day
    assert a_trades[0].datetime != gap_day


def test_default_penalty_does_not_change_cash_or_fill_missing_bars(tmp_path) -> None:
    last_a = START + timedelta(days=4)

    engine, _ = _run(tmp_path, _bars(), close_after=last_a)

    assert engine.strategy.close_attempted
    assert engine.cash == pytest.approx(engine.strategy.cash_after_open)
    assert engine.delist_paid == 0
    assert engine.delisted == {}
    assert all(
        trade.vt_symbol != A_SYMBOL or trade.datetime <= last_a
        for trade in engine.trades.values()
    )


@pytest.mark.parametrize("penalty", [-0.1, float("nan"), float("inf")])
def test_delist_penalty_must_be_finite_and_non_negative(tmp_path, penalty: float) -> None:
    with pytest.raises(ValueError, match="delist_penalty must be finite"):
        BacktestingEngine(_lab(tmp_path), delist_penalty=penalty)
