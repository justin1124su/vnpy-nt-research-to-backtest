from __future__ import annotations

import pandas as pd
import pytest
from vnpy_nt.bars import dollar_bars, volume_bars


def _minute_frame(
    symbol: str,
    timestamps: list[str],
    *,
    quote_volume: list[float],
    volume: list[float] | None = None,
) -> pd.DataFrame:
    count = len(timestamps)
    prices = [10.0 + 10 * index for index in range(count)]
    return pd.DataFrame(
        {
            "symbol": symbol,
            "ts": pd.to_datetime(timestamps, utc=True),
            "open": prices,
            "high": [price + 2 for price in prices],
            "low": [price - 2 for price in prices],
            "close": [price + 1 for price in prices],
            "volume": volume or [1.0] * count,
            "quote_volume": quote_volume,
            "is_gap": False,
        }
    )


def test_dollar_bars_aggregate_ohlcv_and_reset_overshoot() -> None:
    frame = _minute_frame(
        "AAA",
        [
            "2024-01-01 00:01",
            "2024-01-01 00:02",
            "2024-01-01 00:03",
        ],
        quote_volume=[12, 8, 2],
        volume=[1, 2, 3],
    )

    bars = dollar_bars(frame, threshold=10)

    assert len(bars) == 2
    assert bars.loc[0, "ts"] == pd.Timestamp("2024-01-01 00:01", tz="UTC")
    assert bars.loc[0, "ts_open"] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert bars.loc[0, ["open", "high", "low", "close"]].tolist() == [
        10.0,
        12.0,
        8.0,
        11.0,
    ]
    assert bars.loc[0, ["volume", "quote_volume", "n_minutes", "threshold"]].tolist() == [
        1.0,
        12.0,
        1,
        10.0,
    ]
    assert bars.loc[1, "ts"] == pd.Timestamp("2024-01-01 00:03", tz="UTC")
    assert bars.loc[1, "n_minutes"] == 2
    assert bars.loc[1, "quote_volume"] == 10


def test_dollar_bars_skip_gap_minutes() -> None:
    frame = _minute_frame(
        "AAA",
        ["2024-01-01 00:01", "2024-01-01 00:02", "2024-01-01 00:03"],
        quote_volume=[6, 100, 4],
    )
    frame.loc[1, "is_gap"] = True

    bars = dollar_bars(frame, threshold=10)

    assert len(bars) == 1
    assert bars.loc[0, "ts"] == pd.Timestamp("2024-01-01 00:03", tz="UTC")
    assert bars.loc[0, "n_minutes"] == 2
    assert bars.loc[0, "quote_volume"] == 10


def test_volume_bars_accumulate_volume_not_quote_volume() -> None:
    frame = _minute_frame(
        "AAA",
        ["2024-01-01 00:01", "2024-01-01 00:02"],
        quote_volume=[100, 100],
        volume=[2, 3],
    )

    bars = volume_bars(frame, threshold=5)

    assert len(bars) == 1
    assert bars.loc[0, "ts"] == pd.Timestamp("2024-01-01 00:02", tz="UTC")
    assert bars.loc[0, "volume"] == 5
    assert bars.loc[0, "quote_volume"] == 200


def test_dynamic_dollar_threshold_is_based_only_on_past_days() -> None:
    rows = []
    for day in range(4):
        rows.extend(
            _minute_frame(
                "AAA",
                [f"2024-01-{day + 1:02d} 00:01", f"2024-01-{day + 1:02d} 00:02"],
                quote_volume=[10, 10],
            ).to_dict("records")
        )
    original = pd.DataFrame(rows)
    changed = original.copy()
    changed.loc[changed["ts"].ge(pd.Timestamp("2024-01-03", tz="UTC")), "quote_volume"] *= 50

    bars_before = dollar_bars(original, bars_per_day=1, lookback_days=1)
    bars_after = dollar_bars(changed, bars_per_day=1, lookback_days=1)
    cutoff = pd.Timestamp("2024-01-02 23:59", tz="UTC")
    before_past = bars_before.loc[bars_before["ts"].le(cutoff)].reset_index(drop=True)
    after_past = bars_after.loc[bars_after["ts"].le(cutoff)].reset_index(drop=True)

    assert not before_past.empty
    pd.testing.assert_frame_equal(before_past, after_past)
    assert before_past["threshold"].eq(20).all()


def test_dynamic_threshold_counts_all_gap_day_as_zero_volume() -> None:
    timestamps = pd.date_range("2024-01-01 00:01", periods=4, freq="D", tz="UTC")
    frame = pd.DataFrame(
        {
            "symbol": "AAA",
            "ts": timestamps,
            "open": [100.0, float("nan"), 100.0, 100.0],
            "high": [101.0, float("nan"), 101.0, 101.0],
            "low": [99.0, float("nan"), 99.0, 99.0],
            "close": [100.0, float("nan"), 100.0, 100.0],
            "volume": [1.0, 0.0, 1.0, 1.0],
            "quote_volume": [100.0, 0.0, 100.0, 100.0],
            "is_gap": [False, True, False, False],
        }
    )

    bars = dollar_bars(frame, bars_per_day=1, lookback_days=2)
    day_after_gap = bars.loc[bars["ts"].dt.date.eq(pd.Timestamp("2024-01-03").date())]

    assert not day_after_gap.empty
    assert day_after_gap["threshold"].eq(50).all()


def test_dynamic_threshold_excludes_partial_first_day() -> None:
    def make_frame(first_minute: str, first_day_volumes: list[float]) -> pd.DataFrame:
        timestamps = []
        quote_volumes = []
        for day in range(4):
            date = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=day)
            start = (
                pd.Timestamp(first_minute, tz="UTC")
                if day == 0
                else date + pd.Timedelta(minutes=1)
            )
            timestamps.extend(pd.date_range(start, periods=2, freq="min"))
            quote_volumes.extend(first_day_volumes if day == 0 else [10.0, 10.0])
        close = [100.0] * len(timestamps)
        return pd.DataFrame(
            {
                "symbol": "AAA",
                "ts": timestamps,
                "open": close,
                "high": [value + 1 for value in close],
                "low": [value - 1 for value in close],
                "close": close,
                "volume": [1.0] * len(timestamps),
                "quote_volume": quote_volumes,
                "is_gap": False,
            }
        )

    complete = dollar_bars(
        make_frame("2024-01-01 00:01", [10.0, 10.0]),
        bars_per_day=1,
        lookback_days=2,
    )
    partial = dollar_bars(
        make_frame("2024-01-01 12:01", [100.0, 100.0]),
        bars_per_day=1,
        lookback_days=2,
    )

    assert partial.loc[0, "ts"].date() > complete.loc[0, "ts"].date()
    assert partial.loc[0, "threshold"] == 20


def test_dict_thresholds_are_applied_per_symbol() -> None:
    frame = pd.concat(
        [
            _minute_frame(
                "AAA",
                ["2024-01-01 00:01", "2024-01-01 00:02"],
                quote_volume=[5, 5],
            ),
            _minute_frame(
                "BBB",
                ["2024-01-01 00:01", "2024-01-01 00:02"],
                quote_volume=[5, 5],
            ),
        ],
        ignore_index=True,
    )

    bars = dollar_bars(frame, threshold={"AAA": 5, "BBB": 10})

    assert bars.groupby("symbol").size().to_dict() == {"AAA": 2, "BBB": 1}
    assert bars.loc[bars["symbol"].eq("AAA"), "threshold"].eq(5).all()
    assert bars.loc[bars["symbol"].eq("BBB"), "threshold"].eq(10).all()


@pytest.mark.parametrize(
    ("threshold", "bars_per_day"),
    [(None, None), (10, 1), (None, 0)],
)
def test_bar_threshold_configuration_is_validated(threshold, bars_per_day) -> None:
    frame = _minute_frame("AAA", ["2024-01-01 00:01"], quote_volume=[10])

    with pytest.raises(ValueError):
        dollar_bars(frame, threshold=threshold, bars_per_day=bars_per_day)
