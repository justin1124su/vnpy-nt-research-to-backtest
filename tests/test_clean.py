import numpy as np
import pandas as pd
import pytest
from vnpy_nt.clean import clean_bars, merge_sources, normalize_symbol
from vnpy_nt.data import (
    bars_to_alpha_frame,
    resample_close_stamped,
    to_alpha_frame,
    to_bar_data,
)
from vnpy_nt.research import (
    LinearAlphaPipeline,
    WalkForwardSplitter,
    _require_contiguous_symbols,
)


def _raw_bars(
    symbol: str = "btcusdt",
    periods: int = 5,
    start: str = "2024-01-01 00:01",
) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=periods, freq="min")
    prices = 100.0 + np.arange(periods)
    closes = prices + 0.5
    return pd.DataFrame(
        {
            "symbol": symbol,
            "ts": timestamps,
            "open": prices,
            "high": prices + 1,
            "low": prices - 1,
            "close": closes,
            "volume": 1.0,
            "quote_volume": closes,
        }
    )


def test_clean_rejects_empty_and_missing_required_columns() -> None:
    with pytest.raises(ValueError, match="empty"):
        clean_bars(pd.DataFrame())

    with pytest.raises(ValueError, match="close"):
        clean_bars(pd.DataFrame({"symbol": ["BTCUSDT"]}))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" btcusdt ", "BTCUSDT"),
        ("BTCUSDT.GLOBAL", "BTCUSDT"),
        ("BTC/USDT:USDT", "BTCUSDT"),
        ("eth-usdt", "ETHUSDT"),
    ],
)
def test_normalize_symbol(raw: str, expected: str) -> None:
    assert normalize_symbol(raw) == expected


def test_clean_deduplicates_normalized_symbols_and_rejects_conflicts() -> None:
    frame = _raw_bars()
    duplicate = frame.iloc[[1]].copy()
    duplicate["symbol"] = "BTCUSDT"
    cleaned, report = clean_bars(
        pd.concat([frame, duplicate], ignore_index=True),
        source="test",
    )

    assert len(cleaned) == len(frame)
    assert report.rows_in == len(frame) + 1
    assert report.per_symbol.loc["BTCUSDT", "duplicates_dropped"] == 1
    assert report.source == cleaned.attrs["source"] == "test"

    conflicting = duplicate.copy()
    conflicting["close"] += 0.1
    with pytest.raises(ValueError, match="multiple data sources|misaligned indexes"):
        clean_bars(pd.concat([frame, conflicting], ignore_index=True))


def test_clean_uses_utc_shifts_open_stamps_and_rejects_unaligned_times() -> None:
    naive = _raw_bars()
    cleaned, _ = clean_bars(naive, outlier_window=2)
    assert str(cleaned["ts"].dt.tz) == "UTC"

    open_stamped = _raw_bars(start="2024-01-01 00:00", periods=2)
    shifted, _ = clean_bars(open_stamped, stamp="open", outlier_window=2)
    assert shifted["ts"].tolist() == list(
        pd.date_range("2024-01-01 00:01", periods=2, freq="min", tz="UTC")
    )

    unaligned = _raw_bars(periods=1)
    unaligned.loc[0, "ts"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="align"):
        clean_bars(unaligned)


def test_clean_estimates_missing_quote_volume() -> None:
    cleaned, report = clean_bars(
        _raw_bars().drop(columns="quote_volume"),
        outlier_window=2,
    )

    assert report.quote_volume_estimated
    assert report.per_symbol.loc["BTCUSDT", "quote_volume_estimated"] == len(cleaned)
    np.testing.assert_allclose(cleaned["quote_volume"], cleaned["close"])


def test_clean_estimates_missing_quote_volume_values_per_row() -> None:
    frame = _raw_bars()
    frame.loc[2, "quote_volume"] = np.nan

    cleaned, report = clean_bars(frame, outlier_window=2)
    estimated = cleaned.loc[
        cleaned["ts"].eq(pd.Timestamp("2024-01-01 00:03", tz="UTC"))
    ].iloc[0]

    assert estimated["quote_volume"] == estimated["close"] * estimated["volume"]
    assert report.quote_volume_estimated
    assert report.per_symbol.loc["BTCUSDT", "quote_volume_estimated"] == 1


def test_clean_estimates_infinite_quote_volume() -> None:
    frame = _raw_bars()
    frame.loc[2, "quote_volume"] = np.inf

    cleaned, report = clean_bars(frame, outlier_window=2)
    estimated = cleaned.loc[
        cleaned["ts"].eq(pd.Timestamp("2024-01-01 00:03", tz="UTC"))
    ].iloc[0]

    assert estimated["quote_volume"] == estimated["close"] * estimated["volume"]
    assert report.per_symbol.loc["BTCUSDT", "quote_volume_estimated"] == 1


def test_clean_masks_invalid_bars_and_can_raise() -> None:
    frame = _raw_bars()
    frame.loc[2, "high"] = frame.loc[2, "low"] - 1

    cleaned, report = clean_bars(frame, outlier_window=2)
    invalid = cleaned.loc[cleaned["ts"].eq(pd.Timestamp("2024-01-01 00:03", tz="UTC"))]

    assert invalid["is_gap"].item()
    assert invalid[["open", "high", "low", "close"]].isna().all(axis=None)
    assert invalid["volume"].item() == 0
    assert report.per_symbol.loc["BTCUSDT", "invalid_masked"] == 1
    with pytest.raises(ValueError, match="invalid OHLCV rows"):
        clean_bars(frame, on_invalid="raise", outlier_window=2)


def test_clean_masks_infinite_ohlc_and_volume_and_can_raise() -> None:
    frame = _raw_bars()
    frame.loc[1, "high"] = np.inf
    frame.loc[3, "volume"] = -np.inf

    cleaned, report = clean_bars(frame, outlier_window=2)
    invalid = cleaned.loc[cleaned["is_gap"]]

    assert len(invalid) == 2
    assert invalid[["open", "high", "low", "close"]].isna().all(axis=None)
    assert report.per_symbol.loc["BTCUSDT", "invalid_masked"] == 2
    with pytest.raises(ValueError, match="invalid OHLCV rows"):
        clean_bars(frame, on_invalid="raise", outlier_window=2)


def test_clean_fills_interior_gaps_and_preserves_late_listing_bounds() -> None:
    frame = _raw_bars(periods=5).drop(index=2)
    late = _raw_bars(
        symbol="eth-usdt",
        periods=3,
        start="2024-01-01 00:03",
    )
    frame = pd.concat([frame, late], ignore_index=True)

    nan_filled, report = clean_bars(frame, fill="nan", outlier_window=2)
    btc_gap = nan_filled.loc[
        nan_filled["symbol"].eq("BTCUSDT")
        & nan_filled["ts"].eq(pd.Timestamp("2024-01-01 00:03", tz="UTC"))
    ].iloc[0]
    assert pd.isna(btc_gap["close"])
    assert btc_gap["volume"] == 0
    assert btc_gap["is_gap"]
    assert report.per_symbol.loc["BTCUSDT", "gaps_filled"] >= 1
    assert nan_filled.loc[nan_filled["symbol"].eq("ETHUSDT"), "ts"].min() == pd.Timestamp(
        "2024-01-01 00:03",
        tz="UTC",
    )

    forward_filled, _ = clean_bars(frame, fill="ffill", outlier_window=2)
    ffilled_gap = forward_filled.loc[
        forward_filled["symbol"].eq("BTCUSDT")
        & forward_filled["ts"].eq(pd.Timestamp("2024-01-01 00:03", tz="UTC"))
    ].iloc[0]
    assert ffilled_gap["open"] == ffilled_gap["high"] == ffilled_gap["low"]
    assert ffilled_gap["low"] == ffilled_gap["close"]
    assert ffilled_gap["volume"] == 0
    assert ffilled_gap["is_gap"]
    assert len(to_bar_data(forward_filled, "1m")) == len(forward_filled)


def test_clean_flags_outliers_without_changing_values_or_using_future_data() -> None:
    frame = _raw_bars(periods=80)
    frame.loc[60, ["open", "high", "low", "close"]] = [100, 1001, 99, 1000]
    spike_time = frame.loc[60, "ts"]

    cleaned, _ = clean_bars(frame, outlier_mad=5, outlier_window=30)
    spike = cleaned.loc[cleaned["ts"].eq(pd.Timestamp(spike_time, tz="UTC"))].iloc[0]
    assert spike["is_outlier"]
    assert spike["close"] == 1000

    changed_future = frame.copy()
    changed_future.loc[61:, ["open", "high", "low", "close"]] *= 5
    changed, _ = clean_bars(changed_future, outlier_mad=5, outlier_window=30)
    before_spike = cleaned["ts"] < pd.Timestamp(spike_time, tz="UTC")
    pd.testing.assert_series_equal(
        cleaned.loc[before_spike, "is_outlier"].reset_index(drop=True),
        changed.loc[before_spike, "is_outlier"].reset_index(drop=True),
    )


def test_clean_outlier_detection_survives_a_recent_masked_minute() -> None:
    frame = _raw_bars(periods=80)
    frame.loc[50, "high"] = frame.loc[50, "low"] - 1
    frame.loc[60, ["open", "high", "low", "close"]] = [100, 1001, 99, 1000]

    cleaned, _ = clean_bars(frame, outlier_mad=5, outlier_window=30)
    spike = cleaned.loc[
        cleaned["ts"].eq(pd.Timestamp(frame.loc[60, "ts"], tz="UTC"))
    ].iloc[0]

    assert spike["is_outlier"]


def test_merge_sources_reports_coverage_gaps_and_aligns_timezones() -> None:
    utc_times = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    base = pd.DataFrame(
        {
            "symbol": ["btcusdt"] * 5 + ["ETHUSDT"] * 2,
            "ts": [*utc_times, *utc_times[:2]],
            "value": range(7),
        }
    )
    other_times = utc_times[[1, 3]].tz_convert("Asia/Taipei")
    other = pd.DataFrame(
        {
            "symbol": ["BTC/USDT:USDT", "BTCUSDT.GLOBAL", "SOLUSDT"],
            "ts": [*other_times, pd.Timestamp("2024-01-01 12:00", tz="Asia/Taipei")],
            "value": [10, 30, 99],
        }
    )

    merged, diagnostics = merge_sources(base, other)

    assert str(merged["ts"].dt.tz) == "UTC"
    assert len(merged.loc[merged["symbol"].eq("BTCUSDT") & merged["value_other"].notna()]) == 2
    assert diagnostics.loc["BTCUSDT", "before_other_first"] == 1
    assert diagnostics.loc["BTCUSDT", "after_other_last"] == 1
    assert diagnostics.loc["BTCUSDT", "other_interior_missing"] == 1
    assert diagnostics.loc["ETHUSDT", "symbol_missing_in_other"] == 2
    assert diagnostics.loc["SOLUSDT", "only_in_other"] == 1


def test_merge_sources_counts_null_other_payload_as_interior_missing() -> None:
    timestamps = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    base = pd.DataFrame({"symbol": "BTCUSDT", "ts": timestamps, "close": [1, 2, 3]})
    other = pd.DataFrame(
        {"symbol": "BTCUSDT", "ts": timestamps, "close": [1, np.nan, 3]}
    )

    _, diagnostics = merge_sources(base, other)

    assert diagnostics.loc["BTCUSDT", "other_interior_missing"] == 1


def test_resample_uses_valid_minutes_and_preserves_gap_bucket() -> None:
    frame = _raw_bars(periods=60, start="2024-01-01 00:01")
    frame["is_gap"] = False
    frame["is_outlier"] = False
    frame.loc[20, ["open", "high", "low", "close"]] = np.nan
    frame.loc[20, ["volume", "quote_volume"]] = 0
    frame.loc[20, "is_gap"] = True
    frame.loc[10, "is_outlier"] = True

    dropped, dropped_count = resample_close_stamped(frame, "1h")
    preserved, gap_count = resample_close_stamped(
        frame,
        "1h",
        incomplete="gap",
    )

    assert dropped.empty
    assert dropped_count == 1
    assert gap_count == 1
    assert len(preserved) == 1
    assert preserved.loc[0, "is_gap"]
    assert preserved.loc[0, "is_outlier"]
    assert preserved.loc[0, ["open", "high", "low", "close"]].isna().all()
    assert preserved.loc[0, "volume"] == preserved.loc[0, "quote_volume"] == 0
    assert preserved.loc[0, "coverage"] == pytest.approx(59 / 60)


def test_resample_rejects_gap_mode_without_full_requirement() -> None:
    frame = _raw_bars(periods=3)

    with pytest.raises(ValueError, match="require_full=True"):
        resample_close_stamped(
            frame,
            "1h",
            require_full=False,
            incomplete="gap",
        )


def test_resample_ignores_forward_filled_prices_in_gap_minutes() -> None:
    frame = _raw_bars(periods=61, start="2024-01-01 00:00").drop(index=1)
    cleaned, _ = clean_bars(frame, fill="ffill", outlier_window=10)
    hourly, _ = resample_close_stamped(cleaned, "1h", require_full=False)
    first_bucket = hourly.loc[
        hourly["ts"].eq(pd.Timestamp("2024-01-01 01:00", tz="UTC"))
    ].iloc[0]
    first_valid = cleaned.loc[
        cleaned["ts"].eq(pd.Timestamp("2024-01-01 00:02", tz="UTC"))
    ].iloc[0]

    assert first_bucket["is_gap"]
    assert first_bucket["open"] == first_valid["open"]

    all_invalid = _raw_bars(periods=60, start="2024-01-01 00:01")
    all_invalid["high"] = all_invalid["low"] - 1
    all_gap, _ = clean_bars(all_invalid, fill="ffill", outlier_window=10)
    all_gap_hourly, _ = resample_close_stamped(
        all_gap,
        "1h",
        require_full=False,
    )

    assert all_gap_hourly.loc[0, "is_gap"]
    assert all_gap_hourly.loc[0, ["open", "high", "low", "close"]].isna().all()


def _daily_minutes_with_gaps(gap_count: int) -> pd.DataFrame:
    frame = _raw_bars(periods=1440, start="2024-01-01 00:01")
    frame["is_gap"] = False
    frame.loc[: gap_count - 1, ["open", "high", "low", "close"]] = np.nan
    frame.loc[: gap_count - 1, ["volume", "quote_volume"]] = 0
    frame.loc[: gap_count - 1, "is_gap"] = True
    return frame


def test_daily_resample_uses_minimum_coverage_for_complete_buckets() -> None:
    day_72_missing = _daily_minutes_with_gaps(72)
    accepted, accepted_dropped = resample_close_stamped(
        day_72_missing,
        "1d",
        min_coverage=0.95,
    )

    assert accepted_dropped == 0
    assert len(accepted) == 1
    assert accepted.loc[0, "is_gap"]
    assert accepted.loc[0, "coverage"] == pytest.approx(1368 / 1440)
    assert accepted.loc[0, "open"] == day_72_missing.loc[72, "open"]
    assert accepted.loc[0, "volume"] == 1368

    day_73_missing = _daily_minutes_with_gaps(73)
    as_gap, gap_dropped = resample_close_stamped(
        day_73_missing,
        "1d",
        incomplete="gap",
        min_coverage=0.95,
    )
    as_dropped, drop_count = resample_close_stamped(
        day_73_missing,
        "1d",
        min_coverage=0.95,
    )

    assert gap_dropped == drop_count == 1
    assert len(as_gap) == 1
    assert as_gap.loc[0, "coverage"] == pytest.approx(1367 / 1440)
    assert as_gap.loc[0, "is_gap"]
    assert as_gap.loc[0, ["open", "high", "low", "close"]].isna().all()
    assert as_dropped.empty


def test_forward_filled_minutes_do_not_contribute_to_daily_coverage() -> None:
    frame = _raw_bars(periods=1440, start="2024-01-01 00:01").drop(
        index=range(500, 600)
    )
    cleaned, _ = clean_bars(frame, fill="ffill", outlier_window=30)

    daily, dropped = resample_close_stamped(
        cleaned,
        "1d",
        incomplete="gap",
        min_coverage=0.95,
    )

    assert cleaned["is_gap"].sum() == 100
    assert dropped == 1
    assert daily.loc[0, "coverage"] == pytest.approx(1340 / 1440)
    assert daily.loc[0, ["open", "high", "low", "close"]].isna().all()


def test_resample_ignores_min_coverage_when_full_requirement_is_disabled() -> None:
    partial = _raw_bars(periods=59, start="2024-01-01 00:02")

    hourly, dropped = resample_close_stamped(
        partial,
        "1h",
        require_full=False,
        min_coverage=1.0,
    )

    assert dropped == 0
    assert len(hourly) == 1
    assert hourly.loc[0, "coverage"] == pytest.approx(59 / 60)


@pytest.mark.parametrize("min_coverage", [0, -0.1, 1.1])
def test_resample_rejects_invalid_minimum_coverage(min_coverage: float) -> None:
    with pytest.raises(ValueError, match="min_coverage"):
        resample_close_stamped(pd.DataFrame(), "1d", min_coverage=min_coverage)


def test_to_bar_data_skips_nan_close_rows() -> None:
    frame = _raw_bars(periods=3)
    frame.loc[1, "close"] = np.nan

    bars = to_bar_data(frame, "1m")

    assert len(bars) == 2
    assert all(bar.close_price == bar.close_price for bar in bars)


def test_to_alpha_frame_matches_bars_and_keeps_contiguous_gap_rows() -> None:
    complete = _raw_bars(periods=60, start="2024-01-01 00:01")
    hourly, _ = resample_close_stamped(complete, "1h")

    pd.testing.assert_frame_equal(
        to_alpha_frame(hourly, "1h"),
        bars_to_alpha_frame(to_bar_data(hourly, "1h")),
    )

    with_gap = _raw_bars(periods=60, start="2024-01-01 00:01").drop(index=20)
    cleaned, _ = clean_bars(with_gap, outlier_window=10)
    alpha_frame = to_alpha_frame(cleaned, "1m")
    alpha_frame["label"] = np.arange(len(alpha_frame), dtype=float)
    times = sorted(alpha_frame["datetime"].unique())

    _require_contiguous_symbols(alpha_frame, times)
    result = LinearAlphaPipeline(
        WalkForwardSplitter(train_len=40, test_len=10, min_train=30),
        ic_min=0,
    ).run(alpha_frame, ["close"])

    assert len(alpha_frame) == 60
    assert alpha_frame["close"].isna().sum() == 1
    assert alpha_frame["vwap"].isna().sum() == 1
    assert result.folds


@pytest.mark.parametrize("min_coverage", [1.0, 0.95])
def test_resample_treats_duplicate_minutes_as_incomplete(min_coverage: float) -> None:
    hour = _raw_bars(periods=60, start="2024-01-01 00:01")
    duplicated = pd.concat([hour, hour.iloc[[10]]], ignore_index=True)
    hidden_gap = pd.concat(
        [hour.drop(index=20), hour.iloc[[10]]],
        ignore_index=True,
    )

    for frame in (duplicated, hidden_gap):
        hourly, dropped = resample_close_stamped(
            frame,
            "1h",
            min_coverage=min_coverage,
        )
        assert dropped == 1
        assert hourly.empty
