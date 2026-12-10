from datetime import UTC, datetime

import pandas as pd
import vnpy_nt.data as data_module
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData
from vnpy_nt.data import (
    BAR_QUERY,
    ClickHouseBarLoader,
    bars_to_alpha_frame,
    binance_usdtm_defaults,
    read_parquet_cache,
    resample_close_stamped,
    to_alpha_lab,
    to_bar_data,
    write_parquet_cache,
)


def _minutes(start: str, count: int) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=count, freq="min", tz="UTC")
    return pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "ts": timestamps,
            "open": range(count),
            "high": [value + 2 for value in range(count)],
            "low": [value - 1 for value in range(count)],
            "close": [value + 1 for value in range(count)],
            "volume": [1.0] * count,
            "quote_volume": [10.0] * count,
        }
    )


def test_resample_close_stamped_full_bucket_and_open_stamped_bar() -> None:
    minute_data = _minutes("2024-01-01 00:01", 60)

    hourly, dropped = resample_close_stamped(minute_data, "1h")

    assert dropped == 0
    assert hourly.iloc[0]["ts"] == pd.Timestamp("2024-01-01 01:00", tz="UTC")
    assert hourly.iloc[0]["open"] == 0
    assert hourly.iloc[0]["high"] == 61
    assert hourly.iloc[0]["low"] == -1
    assert hourly.iloc[0]["close"] == 60
    assert hourly.iloc[0]["volume"] == 60
    bar = to_bar_data(hourly, "1h")[0]
    assert bar.datetime == datetime(2024, 1, 1, 0, tzinfo=UTC)
    assert bar.turnover == 600
    assert bar.open_interest == 0
    assert bar.exchange == Exchange.GLOBAL
    assert bar.interval == Interval.HOUR


def test_resample_drops_incomplete_buckets_and_keeps_exact_boundary() -> None:
    minute_data = _minutes("2024-01-01 00:02", 59)

    hourly, dropped = resample_close_stamped(minute_data, "1h")
    partial, _ = resample_close_stamped(minute_data, "1h", require_full=False)

    assert hourly.empty
    assert dropped == 1
    assert partial["ts"].tolist() == [pd.Timestamp("2024-01-01 01:00", tz="UTC")]
    boundary = pd.DataFrame(
        {
            "symbol": ["BTCUSDT", "BTCUSDT"],
            "ts": pd.to_datetime(["2024-01-01 01:00", "2024-01-01 01:01"], utc=True),
            "open": [10, 20],
            "high": [11, 21],
            "low": [9, 19],
            "close": [10.5, 20.5],
            "volume": [1, 1],
            "quote_volume": [10, 20],
        }
    )
    buckets, _ = resample_close_stamped(boundary, "1h", require_full=False)
    assert buckets["ts"].tolist() == [
        pd.Timestamp("2024-01-01 01:00", tz="UTC"),
        pd.Timestamp("2024-01-01 02:00", tz="UTC"),
    ]


def test_loader_uses_parameterized_query() -> None:
    class FakeClient:
        def query_df(self, query: str, parameters: dict) -> pd.DataFrame:
            assert query == BAR_QUERY
            assert parameters == {
                "symbols": ["BTCUSDT"],
                "t0": pd.Timestamp("2024-01-01", tz="UTC"),
                "t1": pd.Timestamp("2024-01-02", tz="UTC"),
            }
            return pd.DataFrame(
                [("BTCUSDT", datetime(2024, 1, 1), 1, 2, 0, 1, 3, 4)],
                columns=[
                    "symbol",
                    "ts",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_volume",
                ],
            )

    loader = ClickHouseBarLoader("", 0, "", "", client=FakeClient())
    result = loader.load(
        ["BTCUSDT"],
        pd.Timestamp("2024-01-01", tz="UTC"),
        pd.Timestamp("2024-01-02", tz="UTC"),
    )
    assert result.shape == (1, 8)
    assert "ts > {t0:DateTime64(3, 'UTC')}" in BAR_QUERY
    assert "ts <= {t1:DateTime64(3, 'UTC')}" in BAR_QUERY


def test_loader_passes_secure_and_extra_client_kwargs(monkeypatch) -> None:
    received = {}

    def fake_get_client(**kwargs):
        received.update(kwargs)
        return object()

    monkeypatch.setattr(data_module, "get_client", fake_get_client)
    ClickHouseBarLoader(
        "remote.example",
        8443,
        "user",
        "password",
        secure=True,
        connect_timeout=12,
    )

    assert received["secure"] is True
    assert received["connect_timeout"] == 12


def test_loader_batches_symbols_with_query_df_and_sorts_results() -> None:
    calls = []

    class FakeClient:
        def query_df(self, query: str, parameters: dict) -> pd.DataFrame:
            assert query == BAR_QUERY
            calls.append(parameters["symbols"])
            return pd.DataFrame(
                [
                    (
                        symbol,
                        pd.Timestamp("2024-01-01", tz="UTC"),
                        1,
                        2,
                        0,
                        1,
                        3,
                        4,
                    )
                    for symbol in parameters["symbols"]
                ],
                columns=[
                    "symbol",
                    "ts",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_volume",
                ],
            )

    loader = ClickHouseBarLoader("", 0, "", "", client=FakeClient())
    result = loader.load(
        ["ETHUSDT", "BTCUSDT", "XRPUSDT"],
        pd.Timestamp("2024-01-01", tz="UTC"),
        pd.Timestamp("2024-01-02", tz="UTC"),
        batch_size=2,
    )

    assert calls == [["ETHUSDT", "BTCUSDT"], ["XRPUSDT"]]
    assert result["symbol"].tolist() == ["BTCUSDT", "ETHUSDT", "XRPUSDT"]


def test_loader_rejects_nonpositive_batch_size() -> None:
    loader = ClickHouseBarLoader("", 0, "", "", client=object())

    try:
        loader.load(
            ["BTCUSDT"],
            pd.Timestamp("2024-01-01", tz="UTC"),
            pd.Timestamp("2024-01-02", tz="UTC"),
            batch_size=0,
        )
    except ValueError as exc:
        assert "batch_size" in str(exc)
    else:
        raise AssertionError("expected a ValueError")


def test_parquet_cache_and_defaults(tmp_path) -> None:
    frame = _minutes("2024-01-01 00:01", 1)
    path = tmp_path / "cache" / "bars.parquet"
    write_parquet_cache(frame, path)

    pd.testing.assert_frame_equal(read_parquet_cache(path), frame)
    assert binance_usdtm_defaults() == {
        "size": 1,
        "rate": 0.0005,
        "slippage": 0,
        "pricetick": None,
        "lot": None,
    }


def test_alpha_frame_uses_close_for_zero_volume_vwap() -> None:
    bar = BarData(
        symbol="BTCUSDT",
        exchange=Exchange.GLOBAL,
        datetime=datetime(2024, 1, 1, tzinfo=UTC),
        interval=Interval.MINUTE,
        open_price=100,
        high_price=101,
        low_price=99,
        close_price=100.5,
        volume=0,
        turnover=0,
        open_interest=0,
        gateway_name="TEST",
    )

    frame = bars_to_alpha_frame([bar])

    assert frame.loc[0, "vwap"] == 100.5


def test_to_alpha_lab_saves_each_symbol_and_interval_separately() -> None:
    class FakeLab:
        saved: list[list[BarData]]

        def __init__(self) -> None:
            self.saved = []

        def save_bar_data(self, bars: list[BarData]) -> None:
            self.saved.append(bars)

    minute = BarData(
        symbol="BTCUSDT",
        exchange=Exchange.GLOBAL,
        datetime=datetime(2024, 1, 1, tzinfo=UTC),
        interval=Interval.MINUTE,
        open_price=100,
        high_price=101,
        low_price=99,
        close_price=100,
        volume=1,
        turnover=100,
        open_interest=0,
        gateway_name="TEST",
    )
    other_symbol = BarData(
        symbol="ETHUSDT",
        exchange=Exchange.GLOBAL,
        datetime=minute.datetime,
        interval=Interval.MINUTE,
        open_price=100,
        high_price=101,
        low_price=99,
        close_price=100,
        volume=1,
        turnover=100,
        open_interest=0,
        gateway_name="TEST",
    )
    daily = BarData(
        symbol="BTCUSDT",
        exchange=Exchange.GLOBAL,
        datetime=minute.datetime,
        interval=Interval.DAILY,
        open_price=100,
        high_price=101,
        low_price=99,
        close_price=100,
        volume=1,
        turnover=100,
        open_interest=0,
        gateway_name="TEST",
    )
    lab = FakeLab()

    to_alpha_lab(lab, [minute, other_symbol, daily])

    assert len(lab.saved) == 3
    assert {(bars[0].vt_symbol, bars[0].interval) for bars in lab.saved} == {
        ("BTCUSDT.GLOBAL", Interval.MINUTE),
        ("ETHUSDT.GLOBAL", Interval.MINUTE),
        ("BTCUSDT.GLOBAL", Interval.DAILY),
    }
