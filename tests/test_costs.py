from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest
import vnpy_nt.portfolio as portfolio_module
from vnpy.trader.constant import Direction, Exchange, Interval, Offset
from vnpy.trader.object import BarData, TradeData
from vnpy_nt.costs import (
    apply_costs,
    cost_sensitivity,
    funding_cashflows,
    impact_costs,
)
from vnpy_nt.portfolio import PortfolioAllocator, Sleeve


def _trade(
    symbol: str,
    direction: Direction,
    timestamp: datetime,
    *,
    price: float = 100,
    volume: float = 1,
) -> TradeData:
    return TradeData(
        symbol=symbol,
        exchange=Exchange.GLOBAL,
        orderid="1",
        tradeid="1",
        direction=direction,
        offset=Offset.OPEN,
        price=price,
        volume=volume,
        datetime=timestamp,
        gateway_name="TEST",
    )


def _funding(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": symbol,
                "ts": pd.Timestamp(timestamp, tz="UTC"),
                "calc_time": pd.Timestamp(timestamp, tz="UTC"),
                "funding_rate": rate,
                "funding_interval_hours": 8,
            }
            for symbol, timestamp, rate in rows
        ]
    )


def test_funding_direction_boundary_stale_mark_and_midnight_date() -> None:
    midnight = datetime(2024, 1, 2, tzinfo=pd.Timestamp("2024-01-02", tz="UTC").tz)
    trades = [
        _trade("BTCUSDT", Direction.LONG, midnight - timedelta(minutes=1), volume=2),
        _trade("BTCUSDT", Direction.SHORT, midnight),
        _trade("ETHUSDT", Direction.SHORT, midnight - timedelta(minutes=2)),
    ]
    marks = pd.DataFrame(
        [
            {
                "symbol": symbol,
                "ts": pd.Timestamp(timestamp, tz="UTC"),
                "close": close,
            }
                for symbol, timestamp, close in [
                    ("BTCUSDT", "2024-01-02 00:00", 100),
                    ("BTCUSDT", "2024-01-02 00:02", 101),
                    ("ETHUSDT", "2024-01-02 00:00", 200),
                ]
        ]
    )
    funding = _funding(
        [
            ("BTCUSDT", "2024-01-02 00:00", 0.001),
            ("BTCUSDT", "2024-01-02 00:01", 0.001),
            ("ETHUSDT", "2024-01-02 00:00", 0.001),
            ("DOGEUSDT", "2024-01-02 00:00", 0.001),
        ]
    )

    result = funding_cashflows(
        trades,
        funding,
        marks,
        sizes={"BTCUSDT.GLOBAL": 3, "ETHUSDT": 2},
        interval="1m",
    )
    btc_midnight = result.loc[
        (result["symbol"] == "BTCUSDT") & (result["ts"] == pd.Timestamp("2024-01-02", tz="UTC"))
    ].iloc[0]
    btc_stale = result.loc[
        (result["symbol"] == "BTCUSDT")
        & (result["ts"] == pd.Timestamp("2024-01-02 00:01", tz="UTC"))
    ].iloc[0]
    eth_midnight = result.loc[result["symbol"] == "ETHUSDT"].iloc[0]

    assert btc_midnight["position"] == 2
    assert btc_midnight["cashflow"] == pytest.approx(-0.6)
    assert btc_midnight["date"] == datetime(2024, 1, 1).date()
    assert not btc_midnight["mark_stale"]
    assert btc_stale["position"] == 1
    assert btc_stale["mark"] == 100
    assert btc_stale["mark_stale"]
    assert btc_stale["cashflow"] == pytest.approx(-0.3)
    assert btc_stale["date"] == datetime(2024, 1, 2).date()
    assert eth_midnight["position"] == -1
    assert eth_midnight["cashflow"] == pytest.approx(0.4)
    assert len(result) == 3


@pytest.mark.parametrize("include_ts", [True, False])
def test_funding_uses_minute_settlement_with_calc_time_milliseconds(
    include_ts: bool,
) -> None:
    settlement = pd.Timestamp("2024-01-02 08:00", tz="UTC")
    funding = pd.DataFrame(
        {
            "symbol": ["BTCUSDT"],
            "calc_time": [settlement + pd.Timedelta(milliseconds=5)],
            "funding_rate": [0.001],
        }
    )
    if include_ts:
        funding["ts"] = settlement
    trades = [
        _trade("BTCUSDT", Direction.LONG, (settlement - pd.Timedelta(minutes=1)).to_pydatetime()),
        _trade("BTCUSDT", Direction.LONG, settlement.to_pydatetime(), volume=10),
    ]
    marks = pd.DataFrame(
        {"symbol": ["BTCUSDT"], "ts": [settlement], "close": [200.0]}
    )

    result = funding_cashflows(
        trades,
        funding,
        marks,
        sizes=1,
        interval="1m",
    )

    assert result.loc[0, "ts"] == settlement
    assert result.loc[0, "position"] == 1
    assert result.loc[0, "mark"] == 200
    assert not result.loc[0, "mark_stale"]


def test_impact_cost_uses_size_and_close_stamp_quote_volume() -> None:
    timestamp = pd.Timestamp("2024-01-01 23:59", tz="UTC")
    trade = _trade("BTCUSDT", Direction.LONG, timestamp.to_pydatetime())
    bars = pd.DataFrame(
        [
            {
                "symbol": "BTCUSDT",
                "ts": timestamp + pd.Timedelta(minutes=1),
                "close": 100,
                "quote_volume": 1000,
            },
            {
                "symbol": "ETHUSDT",
                "ts": timestamp + pd.Timedelta(minutes=1),
                "close": 100,
                "quote_volume": 0,
            },
        ]
    )
    trades = [
        trade,
        _trade("ETHUSDT", Direction.LONG, timestamp.to_pydatetime()),
        _trade(
            "DOGEUSDT",
            Direction.LONG,
            timestamp.to_pydatetime(),
        ),
    ]

    result = impact_costs(
        trades,
        bars,
        sizes={"BTCUSDT.GLOBAL": 2, "ETHUSDT": 1, "DOGEUSDT": 1},
        coef=0.5,
        interval="1m",
        max_participation=0.1,
    )

    btc, eth, doge = result.to_dict("records")
    assert btc["notional"] == 200
    assert btc["participation"] == pytest.approx(0.2)
    assert btc["cost"] == pytest.approx(200 * 0.5 * np.sqrt(0.2))
    assert btc["over_limit"]
    assert not btc["missing_bar"]
    assert eth["missing_bar"] and np.isnan(eth["cost"])
    assert doge["missing_bar"] and np.isnan(doge["cost"])
    with pytest.raises(KeyError, match="no contract size"):
        impact_costs(trades[:1], bars, sizes={"ETHUSDT": 1}, coef=0.5, interval="1m")


def test_impact_cost_accepts_bar_data_and_uses_interval() -> None:
    timestamp = datetime(2024, 1, 1)
    trade = _trade("BTCUSDT", Direction.LONG, timestamp)
    bar = BarData(
        symbol="BTCUSDT",
        exchange=Exchange.GLOBAL,
        datetime=timestamp,
        interval=Interval.MINUTE,
        open_price=100,
        high_price=101,
        low_price=99,
        close_price=100,
        volume=10,
        turnover=1000,
        open_interest=0,
        gateway_name="TEST",
    )

    result = impact_costs(
        [trade],
        [bar],
        sizes=2,
        coef=0.5,
        interval="1m",
    )

    assert result.loc[0, "datetime"] == pd.Timestamp(timestamp, tz="UTC")
    assert result.loc[0, "notional"] == 200
    assert result.loc[0, "participation"] == pytest.approx(0.2)


def test_apply_costs_handles_pandas_and_polars_without_mutation() -> None:
    days = [datetime(2024, 1, day).date() for day in (1, 2)]
    funding = pd.DataFrame({"date": days, "cashflow": [-1.0, 2.0]})
    impact = pd.DataFrame({"date": days, "cost": [3.0, 0.0]})
    pandas_daily = pd.DataFrame({"net_pnl": [100.0, 50.0]}, index=days)
    original = pandas_daily.copy(deep=True)

    pandas_result = apply_costs(pandas_daily, funding=funding, impact=impact)

    assert pandas_result["net_pnl"].tolist() == [96.0, 52.0]
    assert pandas_result["funding"].tolist() == [-1.0, 2.0]
    assert pandas_result["impact"].tolist() == [3.0, 0.0]
    pd.testing.assert_frame_equal(pandas_daily, original)

    polars_daily = pl.DataFrame({"date": days, "net_pnl": [100.0, 50.0]})
    polars_result = apply_costs(polars_daily, funding=funding, impact=impact)

    assert isinstance(polars_result, pl.DataFrame)
    assert polars_result["net_pnl"].to_list() == [96.0, 52.0]
    assert polars_result["funding"].to_list() == [-1.0, 2.0]
    assert polars_daily.columns == ["date", "net_pnl"]


def test_apply_costs_rejects_missing_impact_rows() -> None:
    daily = pd.DataFrame({"net_pnl": [10.0]}, index=[datetime(2024, 1, 1).date()])
    impact = pd.DataFrame({"date": [datetime(2024, 1, 1).date()], "cost": [np.nan]})

    with pytest.raises(ValueError, match="1 missing cost rows"):
        apply_costs(daily, impact=impact)


@pytest.mark.parametrize("daily_kind", ["pandas", "polars"])
@pytest.mark.parametrize("overlay_kind", ["funding", "impact"])
def test_apply_costs_rolls_overlays_forward_to_next_daily_date(
    daily_kind: str,
    overlay_kind: str,
) -> None:
    daily_dates = [datetime(2024, 1, day).date() for day in (1, 4)]
    missing_dates = [datetime(2024, 1, day).date() for day in (2, 3)]
    if daily_kind == "pandas":
        daily = pd.DataFrame({"net_pnl": [0.0, 0.0]}, index=daily_dates)
    else:
        daily = pl.DataFrame({"date": daily_dates, "net_pnl": [0.0, 0.0]})
    if overlay_kind == "funding":
        funding = pd.DataFrame({"date": missing_dates, "cashflow": [1.0, 2.0]})
        impact = None
    else:
        funding = None
        impact = pd.DataFrame({"date": missing_dates, "cost": [1.0, 2.0]})

    result = apply_costs(daily, funding=funding, impact=impact)
    if daily_kind == "pandas":
        assert result.loc[daily_dates[1], "funding"] == pytest.approx(
            3.0 if overlay_kind == "funding" else 0.0
        )
        assert result.loc[daily_dates[1], "impact"] == pytest.approx(
            3.0 if overlay_kind == "impact" else 0.0
        )
    else:
        assert result["funding"].to_list() == [
            0.0,
            3.0 if overlay_kind == "funding" else 0.0,
        ]
        assert result["impact"].to_list() == [
            0.0,
            3.0 if overlay_kind == "impact" else 0.0,
        ]


@pytest.mark.parametrize("daily_kind", ["pandas", "polars"])
@pytest.mark.parametrize("overlay_kind", ["funding", "impact"])
def test_apply_costs_rejects_overlays_after_last_daily_date(
    daily_kind: str,
    overlay_kind: str,
) -> None:
    daily_dates = [datetime(2024, 1, 1).date()]
    late_dates = [datetime(2024, 1, day).date() for day in range(2, 8)]
    amounts = [float(value) for value in range(1, 7)]
    if daily_kind == "pandas":
        daily = pd.DataFrame({"net_pnl": [0.0]}, index=daily_dates)
    else:
        daily = pl.DataFrame({"date": daily_dates, "net_pnl": [0.0]})
    if overlay_kind == "funding":
        funding = pd.DataFrame({"date": late_dates, "cashflow": amounts})
        impact = None
    else:
        funding = None
        impact = pd.DataFrame({"date": late_dates, "cost": amounts})

    with pytest.raises(
        ValueError,
        match=rf"{overlay_kind} overlay.*2024-01-02.*2024-01-06.*total=21",
    ):
        apply_costs(daily, funding=funding, impact=impact)


def test_cost_sensitivity_matches_one_x_and_keeps_funding_fixed() -> None:
    daily = pd.DataFrame(
        {
            "total_pnl": [100.0, 100.0],
            "net_pnl": [97.0, 97.0],
            "commission": [2.0, 2.0],
            "slippage": [1.0, 1.0],
            "impact": [3.0, 3.0],
            "funding": [1.0, -1.0],
        }
    )

    result = cost_sensitivity(daily, capital=1000, multipliers=(1.0, 2.0))

    assert result.loc[1.0, "total_net_pnl"] == pytest.approx(188)
    assert result.loc[2.0, "total_net_pnl"] == pytest.approx(176)
    assert result.loc[1.0, "max_drawdown"] == pytest.approx(0)
    assert result.loc[2.0, "total_return"] == pytest.approx(0.176)

    with_funding = apply_costs(
        daily.set_index(pd.Index([datetime(2024, 1, day).date() for day in (1, 2)])),
        funding=pd.DataFrame(
            {
                "date": [datetime(2024, 1, 1).date(), datetime(2024, 1, 2).date()],
                "cashflow": [1.0, -1.0],
            }
        ),
        impact=pd.DataFrame(
            {
                "date": [datetime(2024, 1, 1).date(), datetime(2024, 1, 2).date()],
                "cost": [3.0, 3.0],
            }
        ),
    )
    assert result.loc[1.0, "total_net_pnl"] == pytest.approx(with_funding["net_pnl"].sum())


def test_cost_sensitivity_keeps_delist_cost_fixed() -> None:
    daily = pd.DataFrame(
        {
            "total_pnl": [100.0, 80.0],
            "commission": [2.0, 3.0],
            "impact": [3.0, 5.0],
            "funding": [1.0, -1.0],
            "delist_cost": [4.0, 5.0],
        }
    )

    result = cost_sensitivity(daily, capital=1000, multipliers=(1.0, 2.0))

    expected_one_x = (
        daily["total_pnl"]
        - daily["commission"]
        - daily["impact"]
        + daily["funding"]
        - daily["delist_cost"]
    ).sum()
    assert result.loc[1.0, "total_net_pnl"] == pytest.approx(expected_one_x)
    assert (
        result.loc[1.0, "total_net_pnl"] - result.loc[2.0, "total_net_pnl"]
        == pytest.approx((daily["commission"] + daily["impact"]).sum())
    )


def test_cost_sensitivity_rejects_missing_delist_cost() -> None:
    daily = pd.DataFrame(
        {
            "total_pnl": [100.0, 80.0],
            "delist_cost": [4.0, np.nan],
        }
    )

    with pytest.raises(ValueError, match="delist_cost has 1 missing cost rows"):
        cost_sensitivity(daily, capital=1000, multipliers=(1.0,))


def test_cost_sensitivity_reports_equity_drawdown_as_percent() -> None:
    daily = pd.DataFrame({"total_pnl": [100.0, -200.0]})

    result = cost_sensitivity(daily, capital=1000, multipliers=(1.0,))

    assert result.loc[1.0, "max_drawdown"] == pytest.approx(-200 / 1100 * 100)


def test_portfolio_applies_funding_at_sleeve_layer(monkeypatch) -> None:
    timestamp = datetime(2024, 1, 1)
    bars = [
        BarData(
            symbol="BTCUSDT",
            exchange=Exchange.GLOBAL,
            datetime=timestamp + timedelta(days=offset),
            interval=Interval.DAILY,
            open_price=100,
            high_price=101,
            low_price=99,
            close_price=100,
            volume=10,
            turnover=10_000,
            open_interest=0,
            gateway_name="TEST",
        )
        for offset in range(2)
    ]
    trade = _trade("BTCUSDT", Direction.LONG, timestamp)
    daily_dates = [bar.datetime.date() for bar in bars]

    class FakeEngine:
        def __init__(self) -> None:
            self.trades = {"trade": trade}

        def set_parameters(self, **kwargs) -> None:
            self.size = kwargs["size"]

        def add_strategy(self, *args) -> None:
            pass

        def set_history(self, history) -> None:
            self.history = history

        def run_backtesting(self) -> None:
            pass

        def calculate_result(self) -> pd.DataFrame:
            return pd.DataFrame({"net_pnl": [10.0, 10.0]}, index=daily_dates)

    monkeypatch.setattr(portfolio_module, "CtaBacktestingEngine", FakeEngine)
    sleeve = Sleeve(
        name="only",
        kind="cta",
        strategy_class=object,
        setting={},
        symbols=["BTCUSDT.GLOBAL"],
        base_capital=1000,
    )
    common = {
        "sleeves": [sleeve],
        "weight_method": {"only": 1},
        "schedule": None,
        "rate": 0,
        "slippage": 0,
    }
    without_funding = PortfolioAllocator(**common).run(bars)
    funding = _funding([("BTCUSDT", "2024-01-02 00:00", 0.01)])
    with_funding = PortfolioAllocator(**common, funding=funding).run(bars)

    np.testing.assert_allclose(
        with_funding["net_pnl"].to_numpy() - without_funding["net_pnl"].to_numpy(),
        [-1.0, 0.0],
    )


def test_allocator_skips_overlay_for_symbol_without_daily_results(monkeypatch) -> None:
    bars = [
        BarData(
            symbol=symbol,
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
        for symbol in ("BTCUSDT", "ETHUSDT")
    ]

    class FakeEngine:
        def __init__(self) -> None:
            self.trades = {}

        def set_parameters(self, **kwargs) -> None:
            self.vt_symbol = kwargs["vt_symbol"]

        def add_strategy(self, *args) -> None:
            pass

        def set_history(self, history) -> None:
            self.history = history

        def run_backtesting(self) -> None:
            pass

        def calculate_result(self) -> pd.DataFrame:
            if self.vt_symbol.startswith("ETHUSDT"):
                return pd.DataFrame()
            return pd.DataFrame(
                {"net_pnl": [10.0]},
                index=[datetime(2024, 1, 1).date()],
            )

    monkeypatch.setattr(portfolio_module, "CtaBacktestingEngine", FakeEngine)
    sleeve = Sleeve(
        name="two_symbols",
        kind="cta",
        strategy_class=object,
        setting={},
        symbols=["BTCUSDT.GLOBAL", "ETHUSDT.GLOBAL"],
        base_capital=1000,
    )
    allocator = PortfolioAllocator(
        [sleeve],
        schedule=None,
        rate=0,
        slippage=0,
        funding=pd.DataFrame(
            columns=["symbol", "ts", "calc_time", "funding_rate"]
        ),
    )

    result = allocator.run(bars)

    assert len(result) == 1
    assert np.isfinite(result["equity"].iloc[0])


def test_allocator_ignores_funding_outside_engine_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timestamps = [datetime(2024, 1, day) for day in (1, 2, 3)]
    bars = [
        BarData(
            symbol="BTCUSDT",
            exchange=Exchange.GLOBAL,
            datetime=timestamp,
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
        for timestamp in timestamps
    ]
    trade = _trade("BTCUSDT", Direction.LONG, timestamps[0])

    class FakeEngine:
        def __init__(self) -> None:
            self.trades = {"trade": trade}

        def set_parameters(self, **kwargs) -> None:
            self.parameters = kwargs

        def add_strategy(self, *args) -> None:
            pass

        def set_history(self, history) -> None:
            self.history = history

        def run_backtesting(self) -> None:
            pass

        def calculate_result(self) -> pd.DataFrame:
            return pd.DataFrame(
                {"net_pnl": [0.0, 0.0]},
                index=[timestamps[0].date(), timestamps[1].date()],
            )

    monkeypatch.setattr(portfolio_module, "CtaBacktestingEngine", FakeEngine)
    sleeve = Sleeve(
        name="windowed",
        kind="cta",
        strategy_class=object,
        setting={},
        symbols=["BTCUSDT.GLOBAL"],
        base_capital=1000,
        engine_parameters={"start": timestamps[0], "end": timestamps[1]},
    )
    funding = _funding(
        [
            ("BTCUSDT", "2024-01-02 00:00", 0.001),
            ("BTCUSDT", "2024-01-03 00:00", 0.001),
            ("BTCUSDT", "2024-01-04 00:00", 0.001),
        ]
    )
    allocator = PortfolioAllocator(
        [sleeve],
        schedule=None,
        rate=0,
        slippage=0,
        funding=funding,
    )

    result = allocator.run(bars)

    assert list(result.index) == [timestamps[0].date(), timestamps[1].date()]
    assert result["funding"].sum() == pytest.approx(-0.2)


def test_allocator_scales_missing_sleeve_day_funding_on_portfolio_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timestamps = [datetime(2024, 1, day) for day in (1, 2, 3)]
    bars = [
        BarData(
            symbol=symbol,
            exchange=Exchange.GLOBAL,
            datetime=timestamp,
            interval=Interval.DAILY,
            open_price=100,
            high_price=121 if symbol == "ETHUSDT" and timestamp.day == 2 else 101,
            low_price=99,
            close_price=120 if symbol == "ETHUSDT" and timestamp.day == 2 else 100,
            volume=10,
            turnover=1200 if symbol == "ETHUSDT" and timestamp.day == 2 else 1000,
            open_interest=0,
            gateway_name="TEST",
        )
        for symbol, days in (("BTCUSDT", (1, 3)), ("ETHUSDT", (1, 2, 3)))
        for timestamp in (datetime(2024, 1, day) for day in days)
    ]
    trade = _trade("BTCUSDT", Direction.LONG, timestamps[0])
    trade_b = _trade("ETHUSDT", Direction.LONG, timestamps[0])
    all_dates = [timestamp.date() for timestamp in timestamps]

    class FakeEngine:
        def __init__(self) -> None:
            self.trades = {}

        def set_parameters(self, **kwargs) -> None:
            self.vt_symbol = kwargs["vt_symbol"]
            if self.vt_symbol.startswith("BTCUSDT"):
                self.trades = {"trade": trade}
            else:
                self.trades = {"trade": trade_b}

        def add_strategy(self, *args) -> None:
            pass

        def set_history(self, history) -> None:
            self.history = history

        def run_backtesting(self) -> None:
            pass

        def calculate_result(self) -> pd.DataFrame:
            if self.vt_symbol.startswith("BTCUSDT"):
                return pd.DataFrame(
                    {"net_pnl": [0.0, 0.0]},
                    index=[all_dates[0], all_dates[2]],
                )
            return pd.DataFrame(
                {"net_pnl": [0.0, 20.0, 0.0]},
                index=all_dates,
            )

    monkeypatch.setattr(portfolio_module, "CtaBacktestingEngine", FakeEngine)
    sleeves = [
        Sleeve(
            name="a",
            kind="cta",
            strategy_class=object,
            setting={},
            symbols=["BTCUSDT.GLOBAL"],
            base_capital=100,
        ),
        Sleeve(
            name="b",
            kind="cta",
            strategy_class=object,
            setting={},
            symbols=["ETHUSDT.GLOBAL"],
            base_capital=100,
        ),
    ]
    allocator = PortfolioAllocator(
        sleeves,
        weight_method={"a": 0.5, "b": 0.5},
        schedule="D",
        rate=0,
        slippage=0,
        funding=_funding([("BTCUSDT", "2024-01-02 08:00", 0.05)]),
    )

    result = allocator.run(bars)

    assert result.loc[all_dates[1], "funding"] == pytest.approx(-5.0)
    assert result.loc[all_dates[2], "funding"] == pytest.approx(0.0)
    assert result.loc[all_dates[1], "a_scale"] == pytest.approx(1.0)
    assert result.loc[all_dates[2], "a_scale"] == pytest.approx(1.075)
    assert result.loc[all_dates[1], "net_pnl"] == pytest.approx(15.0)


def test_funding_cashflows_discards_nat_and_nonfinite_marks() -> None:
    settlement = pd.Timestamp("2024-01-01 00:03", tz="UTC")
    marks = pd.DataFrame(
        {
            "symbol": ["BTCUSDT"] * 4,
            "ts": [
                pd.Timestamp("2024-01-01 00:01", tz="UTC"),
                pd.NaT,
                pd.Timestamp("2024-01-01 00:02", tz="UTC"),
                pd.Timestamp("2024-01-01 00:04", tz="UTC"),
            ],
            "close": [100.0, 999.0, np.inf, 200.0],
        }
    )

    result = funding_cashflows(
        [_trade("BTCUSDT", Direction.LONG, datetime(2024, 1, 1, tzinfo=settlement.tz))],
        _funding([("BTCUSDT", "2024-01-01 00:03", 0.001)]),
        marks,
        sizes=1.0,
        interval="1m",
    )

    assert len(result) == 1
    assert result.iloc[0]["mark"] == pytest.approx(100.0)
    assert result.iloc[0]["mark_stale"]
