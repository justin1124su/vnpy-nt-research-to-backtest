"""Dollar and volume bars sampled from clean close-stamped minute bars."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

BAR_COLUMNS = [
    "symbol",
    "ts",
    "ts_open",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "n_minutes",
    "threshold",
]
_REQUIRED_COLUMNS = {
    "symbol",
    "ts",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
}


def _check_options(
    df_1m: pd.DataFrame,
    threshold: float | dict[str, float] | None,
    bars_per_day: float | None,
    lookback_days: int,
) -> None:
    missing = _REQUIRED_COLUMNS.difference(df_1m.columns)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")
    if (threshold is None) == (bars_per_day is None):
        raise ValueError("provide exactly one of threshold or bars_per_day")
    if lookback_days <= 0:
        raise ValueError("lookback_days must be positive")
    if bars_per_day is not None and (not np.isfinite(bars_per_day) or bars_per_day <= 0):
        raise ValueError("bars_per_day must be positive and finite")
    if isinstance(threshold, dict):
        if any(not np.isfinite(value) or value <= 0 for value in threshold.values()):
            raise ValueError("threshold values must be positive and finite")
    elif threshold is not None and (not np.isfinite(threshold) or threshold <= 0):
        raise ValueError("threshold must be positive and finite")


def _thresholds_by_day(
    frame: pd.DataFrame,
    measure_column: str,
    bars_per_day: float,
    lookback_days: int,
) -> pd.Series:
    thresholds = pd.Series(np.nan, index=frame.index, dtype="float64")
    valid = frame["_valid"]
    daily = (
        frame.loc[valid].groupby(["symbol", "_utc_day"], sort=True)[measure_column].sum(min_count=1)
    )
    for symbol, rows in frame.groupby("symbol", sort=False):
        days = rows["_utc_day"]
        calendar = pd.date_range(days.min(), days.max(), freq="1D")
        if symbol in daily.index.get_level_values("symbol"):
            daily_values = daily.xs(symbol, level="symbol").reindex(calendar).fillna(0.0)
        else:
            daily_values = pd.Series(0.0, index=calendar, dtype="float64")
        first_day = days.min()
        first_ts = rows.loc[days.eq(first_day), "ts"].min()
        first_expected_ts = first_day - pd.Timedelta(days=1) + pd.Timedelta(minutes=1)
        if first_ts > first_expected_ts:
            daily_values.loc[first_day] = np.nan
        daily_threshold = (
            daily_values.rolling(lookback_days, min_periods=lookback_days).mean().shift(1)
            / bars_per_day
        )
        thresholds.loc[rows.index] = days.map(daily_threshold).to_numpy()
    return thresholds


def _build_bars(
    df_1m: pd.DataFrame,
    threshold: float | dict[str, float] | None,
    *,
    bars_per_day: float | None,
    lookback_days: int,
    measure_column: Literal["volume", "quote_volume"],
) -> pd.DataFrame:
    _check_options(df_1m, threshold, bars_per_day, lookback_days)
    if df_1m.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)

    frame = df_1m.copy()
    frame["symbol"] = frame["symbol"].astype(str)
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="raise")
    if frame.duplicated(["symbol", "ts"]).any():
        raise ValueError("input must not contain duplicate (symbol, ts) rows")
    frame = frame.sort_values(["symbol", "ts"], kind="stable").reset_index(drop=True)
    if "is_gap" in frame:
        is_gap = frame["is_gap"].fillna(True).astype(bool)
    else:
        is_gap = pd.Series(False, index=frame.index)
    frame["_valid"] = frame["close"].notna() & ~is_gap
    for column in ("open", "high", "low", "close", "volume", "quote_volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    measure = frame[measure_column]
    invalid_measure = frame["_valid"] & (
        ~np.isfinite(measure.to_numpy(dtype="float64", na_value=np.nan)) | measure.lt(0)
    )
    if invalid_measure.any():
        raise ValueError(f"valid bars require finite nonnegative {measure_column}")
    frame["_measure"] = measure
    frame["_utc_day"] = frame["ts"].dt.ceil("1D")

    if bars_per_day is not None:
        frame["_threshold"] = _thresholds_by_day(
            frame,
            measure_column,
            bars_per_day,
            lookback_days,
        )
    elif isinstance(threshold, dict):
        missing_symbols = sorted(set(frame["symbol"]) - set(threshold))
        if missing_symbols:
            raise ValueError(f"missing thresholds for symbols: {', '.join(missing_symbols)}")
        frame["_threshold"] = frame["symbol"].map(threshold).astype("float64")
    else:
        frame["_threshold"] = float(threshold)

    bars: list[dict[str, object]] = []
    for symbol, rows in frame.groupby("symbol", sort=False):
        timestamps = rows["ts"].to_numpy()
        opens = rows["open"].to_numpy(dtype="float64", na_value=np.nan)
        highs = rows["high"].to_numpy(dtype="float64", na_value=np.nan)
        lows = rows["low"].to_numpy(dtype="float64", na_value=np.nan)
        closes = rows["close"].to_numpy(dtype="float64", na_value=np.nan)
        volumes = rows["volume"].to_numpy(dtype="float64", na_value=np.nan)
        quote_volumes = rows["quote_volume"].to_numpy(dtype="float64", na_value=np.nan)
        measures = rows["_measure"].to_numpy(dtype="float64", na_value=np.nan)
        thresholds = rows["_threshold"].to_numpy(dtype="float64", na_value=np.nan)
        valid = rows["_valid"].to_numpy(dtype=bool)
        processable = valid & np.isfinite(thresholds) & (thresholds > 0)

        start = -1
        n_minutes = 0
        accumulated_measure = 0.0
        accumulated_volume = 0.0
        accumulated_quote_volume = 0.0
        high = -np.inf
        low = np.inf
        for index in range(len(rows)):
            if not processable[index]:
                continue
            current_threshold = thresholds[index]
            if start < 0:
                start = index
            n_minutes += 1
            accumulated_measure += measures[index]
            accumulated_volume += volumes[index]
            accumulated_quote_volume += quote_volumes[index]
            high = max(high, highs[index])
            low = min(low, lows[index])
            if accumulated_measure >= current_threshold:
                bars.append(
                    {
                        "symbol": symbol,
                        "ts": pd.Timestamp(timestamps[index]),
                        "ts_open": pd.Timestamp(timestamps[start]) - pd.Timedelta(minutes=1),
                        "open": opens[start],
                        "high": high,
                        "low": low,
                        "close": closes[index],
                        "volume": accumulated_volume,
                        "quote_volume": accumulated_quote_volume,
                        "n_minutes": n_minutes,
                        "threshold": current_threshold,
                    }
                )
                start = -1
                n_minutes = 0
                accumulated_measure = 0.0
                accumulated_volume = 0.0
                accumulated_quote_volume = 0.0
                high = -np.inf
                low = np.inf
    return pd.DataFrame.from_records(bars, columns=BAR_COLUMNS)


def dollar_bars(
    df_1m: pd.DataFrame,
    threshold: float | dict[str, float] | None = None,
    *,
    bars_per_day: float | None = None,
    lookback_days: int = 20,
) -> pd.DataFrame:
    """Build approximate dollar bars from 1m input; boundaries fall on minute closes.

    Bars have irregular timestamps and should not be passed directly to cross-sectional
    walk-forward pipelines, which require a shared time grid. They are suited to
    single-symbol research or labeling.
    """
    return _build_bars(
        df_1m,
        threshold,
        bars_per_day=bars_per_day,
        lookback_days=lookback_days,
        measure_column="quote_volume",
    )


def volume_bars(
    df_1m: pd.DataFrame,
    threshold: float | dict[str, float] | None = None,
    *,
    bars_per_day: float | None = None,
    lookback_days: int = 20,
) -> pd.DataFrame:
    """Build approximate volume bars with minute-close boundaries and irregular times.

    Bars should not be passed directly to cross-sectional walk-forward pipelines,
    which require a shared time grid; use them for single-symbol research or labeling.
    Dynamic thresholds use trailing average daily volume to preserve volume units.
    """
    return _build_bars(
        df_1m,
        threshold,
        bars_per_day=bars_per_day,
        lookback_days=lookback_days,
        measure_column="volume",
    )
