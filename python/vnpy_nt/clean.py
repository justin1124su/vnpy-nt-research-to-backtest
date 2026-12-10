"""Normalize and validate OHLCV data from multiple market-data sources."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from vnpy_nt.data import INTERVALS


@dataclass
class CleanReport:
    source: str
    rows_in: int
    rows_out: int
    per_symbol: pd.DataFrame
    quote_volume_estimated: bool


def normalize_symbol(raw: str) -> str:
    """Normalize common exchange suffixes and pair separators."""
    if not isinstance(raw, str):
        raise ValueError("symbol must be a string")
    return (
        raw.strip()
        .upper()
        .split(".", maxsplit=1)[0]
        .split(":", maxsplit=1)[0]
        .translate(str.maketrans("", "", "/-_"))
    )


def _normalize_symbol_series(symbols: pd.Series) -> pd.Series:
    return (
        symbols.astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"\..*$", "", regex=True)
        .str.replace(r":.*$", "", regex=True)
        .str.replace(r"[/_-]", "", regex=True)
    )


def clean_bars(
    df: pd.DataFrame,
    interval: str = "1m",
    stamp: Literal["close", "open"] = "close",
    fill: Literal["nan", "ffill"] = "nan",
    on_invalid: Literal["mask", "raise"] = "mask",
    outlier_mad: float = 10.0,
    outlier_window: int = 1440,
    source: str = "clickhouse",
) -> tuple[pd.DataFrame, CleanReport]:
    """Normalize OHLCV rows to UTC close-stamped bars.

    Naive timestamps are interpreted as UTC. Open-stamped input is shifted by one
    interval before timestamps are checked for grid alignment. Outlier scoring
    approximates rolling MAD with a rolling median of absolute deviations.
    """
    if df.empty:
        raise ValueError("df must not be empty")
    required = {"symbol", "ts", "open", "high", "low", "close", "volume"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    if interval not in INTERVALS:
        raise ValueError(f"unsupported interval: {interval}")
    if stamp not in {"close", "open"}:
        raise ValueError("stamp must be 'close' or 'open'")
    if fill not in {"nan", "ffill"}:
        raise ValueError("fill must be 'nan' or 'ffill'")
    if on_invalid not in {"mask", "raise"}:
        raise ValueError("on_invalid must be 'mask' or 'raise'")
    if outlier_window <= 0:
        raise ValueError("outlier_window must be positive")
    if outlier_mad < 0:
        raise ValueError("outlier_mad must be nonnegative")

    rows_in = len(df)
    frame = df.copy().reset_index(drop=True)
    frame["symbol"] = _normalize_symbol_series(frame["symbol"])
    if frame["symbol"].isna().any() or frame["symbol"].eq("").any():
        raise ValueError("symbol values must not be empty")

    freq, minutes, _ = INTERVALS[interval]
    duration = pd.Timedelta(minutes=minutes)
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True).dt.as_unit("ns")
    if frame["ts"].isna().any():
        raise ValueError("ts values must be valid timestamps")
    if stamp == "open":
        frame["ts"] += duration
    unaligned = frame["ts"].ne(frame["ts"].dt.ceil(freq))
    if unaligned.any():
        sample = frame.loc[unaligned, ["symbol", "ts"]].head(10).to_dict("records")
        raise ValueError(f"timestamps must align to {interval} close boundaries: {sample}")

    numeric_columns = ["open", "high", "low", "close", "volume"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    if "quote_volume" not in frame.columns:
        frame["quote_volume"] = frame["close"] * frame["volume"]
        quote_volume_estimated_mask = pd.Series(True, index=frame.index)
    else:
        frame["quote_volume"] = pd.to_numeric(
            frame["quote_volume"],
            errors="coerce",
        ).astype("float64")
        quote_volume_estimated_mask = pd.Series(
            ~np.isfinite(frame["quote_volume"].to_numpy()),
            index=frame.index,
        )
        frame.loc[quote_volume_estimated_mask, "quote_volume"] = (
            frame.loc[quote_volume_estimated_mask, "close"]
            * frame.loc[quote_volume_estimated_mask, "volume"]
        )
    frame["_quote_volume_estimated"] = quote_volume_estimated_mask
    quote_volume_estimated = bool(quote_volume_estimated_mask.any())

    key_columns = ["symbol", "ts"]
    value_columns = [*numeric_columns, "quote_volume"]
    key_sizes = frame.groupby(key_columns, sort=False, dropna=False).size()
    repeated = key_sizes[key_sizes > 1]
    duplicate_counts = (
        (repeated - 1)
        .groupby(level="symbol")
        .sum()
        .astype("int64")
    )
    if not repeated.empty:
        distinct_values = frame.groupby(
            key_columns,
            sort=False,
            dropna=False,
        )[value_columns].nunique(dropna=False)
        conflicts = distinct_values.gt(1).any(axis=1)
        conflicts = conflicts[conflicts]
        if not conflicts.empty:
            conflict_keys = conflicts.index.to_frame(index=False).head(10)
            raise ValueError(
                "conflicting duplicate (symbol, ts) bars; possible multiple data "
                f"sources or misaligned indexes: {conflict_keys.to_dict('records')}"
            )
        frame = frame.drop_duplicates(key_columns, keep="first").copy()
    estimated_counts = frame.groupby("symbol", sort=False)["_quote_volume_estimated"].sum()

    ohlc_columns = ["open", "high", "low", "close"]
    finite_ohlc = pd.Series(
        np.isfinite(frame[ohlc_columns].to_numpy()).all(axis=1),
        index=frame.index,
    )
    finite_volume = pd.Series(
        np.isfinite(frame["volume"].to_numpy()),
        index=frame.index,
    )
    invalid = (
        ~finite_ohlc
        | frame[ohlc_columns].le(0).any(axis=1)
        | frame["high"].lt(frame[["open", "close", "low"]].max(axis=1))
        | frame["low"].gt(frame[["open", "close", "high"]].min(axis=1))
        | ~finite_volume
        | frame["volume"].lt(0)
    )
    invalid_counts = frame.loc[invalid].groupby("symbol", sort=False).size()
    if invalid.any() and on_invalid == "raise":
        sample = frame.loc[
            invalid,
            ["symbol", "ts", *ohlc_columns, "volume"],
        ].head(10)
        raise ValueError(f"invalid OHLCV rows: {sample.to_dict('records')}")
    frame["is_gap"] = False
    if invalid.any():
        frame.loc[invalid, ohlc_columns] = np.nan
        frame.loc[invalid, ["volume", "quote_volume"]] = 0.0
        frame.loc[invalid, "is_gap"] = True

    bounds = frame.groupby("symbol", sort=True)["ts"].agg(["min", "max"])
    row_counts = (
        (bounds["max"].array.asi8 - bounds["min"].array.asi8)
        // duration.value
        + 1
    ).astype(np.int64)
    total_rows = int(row_counts.sum())
    group_offsets = np.repeat(np.cumsum(row_counts) - row_counts, row_counts)
    grid_ns = np.repeat(bounds["min"].array.asi8, row_counts) + (
        np.arange(total_rows, dtype=np.int64) - group_offsets
    ) * duration.value
    grid = pd.DataFrame(
        {
            "symbol": np.repeat(bounds.index.to_numpy(), row_counts),
            "ts": pd.to_datetime(grid_ns, utc=True),
        }
    )
    frame["_present"] = True
    cleaned = grid.merge(
        frame,
        on=key_columns,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    inserted = cleaned["_present"].isna()
    cleaned["is_gap"] = cleaned["is_gap"].fillna(True).astype(bool) | inserted
    gaps = cleaned["is_gap"]
    cleaned.loc[gaps, ["volume", "quote_volume"]] = 0.0
    if fill == "ffill":
        previous_close = (
            cleaned["close"]
            .where(~gaps)
            .groupby(cleaned["symbol"], sort=False)
            .ffill()
        )
        for column in ohlc_columns:
            cleaned.loc[gaps, column] = previous_close.loc[gaps]

    effective_close = cleaned["close"].where(~cleaned["is_gap"])
    previous_close = (
        effective_close.groupby(cleaned["symbol"], sort=False)
        .ffill()
        .groupby(cleaned["symbol"], sort=False)
        .shift()
    )
    returns = np.log(effective_close / previous_close)
    min_periods = max(2, min(30, outlier_window // 2))
    grouped_returns = returns.groupby(cleaned["symbol"], sort=False)
    rolling_median = grouped_returns.transform(
        lambda values: values.rolling(
            outlier_window,
            min_periods=min_periods,
        )
        .median()
    )
    deviations = (returns - rolling_median).abs()
    rolling_mad = deviations.groupby(cleaned["symbol"], sort=False).transform(
        lambda values: values.rolling(
            outlier_window,
            min_periods=min_periods,
        )
        .median()
    )
    past_median = rolling_median.groupby(cleaned["symbol"], sort=False).shift()
    past_mad = rolling_mad.groupby(cleaned["symbol"], sort=False).shift()
    z_score = (returns - past_median).abs() / (1.4826 * past_mad)
    cleaned["is_outlier"] = z_score.gt(outlier_mad).fillna(False)

    output_columns = [
        "symbol",
        "ts",
        *ohlc_columns,
        "volume",
        "quote_volume",
        "is_gap",
        "is_outlier",
    ]
    cleaned = (
        cleaned[output_columns]
        .sort_values(["symbol", "ts"], kind="stable")
        .reset_index(drop=True)
    )
    cleaned["is_gap"] = cleaned["is_gap"].astype(bool)
    cleaned["is_outlier"] = cleaned["is_outlier"].astype(bool)
    cleaned.attrs["source"] = source

    per_symbol = cleaned.groupby("symbol", sort=True).agg(
        gaps_filled=("is_gap", "sum"),
        outliers=("is_outlier", "sum"),
        first_ts=("ts", "min"),
        last_ts=("ts", "max"),
    )
    per_symbol["duplicates_dropped"] = duplicate_counts.reindex(
        per_symbol.index,
        fill_value=0,
    )
    per_symbol["invalid_masked"] = invalid_counts.reindex(
        per_symbol.index,
        fill_value=0,
    )
    per_symbol["quote_volume_estimated"] = estimated_counts.reindex(
        per_symbol.index,
        fill_value=0,
    )
    per_symbol = per_symbol[
        [
            "duplicates_dropped",
            "invalid_masked",
            "quote_volume_estimated",
            "gaps_filled",
            "outliers",
            "first_ts",
            "last_ts",
        ]
    ]
    per_symbol.index.name = "symbol"
    report = CleanReport(
        source=source,
        rows_in=rows_in,
        rows_out=len(cleaned),
        per_symbol=per_symbol,
        quote_volume_estimated=quote_volume_estimated,
    )
    return cleaned, report


def merge_sources(
    base: pd.DataFrame,
    other: pd.DataFrame,
    suffixes: tuple[str, str] = ("", "_other"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Outer-join two normalized sources and summarize unmatched observations."""
    keys = ["symbol", "ts"]
    for name, frame in (("base", base), ("other", other)):
        missing = sorted(set(keys).difference(frame.columns))
        if missing:
            raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")

    def normalize(frame: pd.DataFrame) -> pd.DataFrame:
        normalized = frame.copy()
        normalized["symbol"] = _normalize_symbol_series(normalized["symbol"])
        normalized["ts"] = pd.to_datetime(normalized["ts"], utc=True).dt.as_unit("ns")
        if normalized["symbol"].isna().any() or normalized["ts"].isna().any():
            raise ValueError("symbol and ts values must not be missing")
        if normalized.duplicated(keys).any():
            raise ValueError("each source must have unique (symbol, ts) keys")
        return normalized

    base_frame = normalize(base)
    other_frame = normalize(other)
    merged = base_frame.merge(
        other_frame,
        on=keys,
        how="outer",
        suffixes=suffixes,
        sort=True,
        indicator="_source_match",
        validate="one_to_one",
    )

    other_bounds = other_frame.groupby("symbol", sort=True)["ts"].agg(
        other_first="min",
        other_last="max",
    )
    other_value_columns = [column for column in other_frame.columns if column not in keys]
    merged_other_columns = [
        f"{column}{suffixes[1]}"
        if column in base_frame.columns
        else column
        for column in other_value_columns
    ]
    missing_other_values = (
        merged[merged_other_columns].isna().any(axis=1)
        if merged_other_columns
        else merged["_source_match"].eq("left_only")
    )
    missing_other_rows = merged["_source_match"].eq("left_only") | (
        merged["_source_match"].eq("both") & missing_other_values
    )
    base_missing = merged.loc[missing_other_rows, ["symbol", "ts"]].merge(
        other_bounds,
        on="symbol",
        how="left",
    )
    base_missing["symbol_missing"] = base_missing["other_first"].isna()
    base_missing["before"] = base_missing["ts"].lt(base_missing["other_first"])
    base_missing["after"] = base_missing["ts"].gt(base_missing["other_last"])
    base_missing["interior"] = (
        ~base_missing["symbol_missing"]
        & ~base_missing["before"]
        & ~base_missing["after"]
    )
    diagnostics = pd.DataFrame(
        index=pd.Index(
            sorted(set(base_frame["symbol"]) | set(other_frame["symbol"])),
            name="symbol",
        )
    )
    for column, mask in (
        ("before_other_first", base_missing["before"]),
        ("after_other_last", base_missing["after"]),
        ("other_interior_missing", base_missing["interior"]),
        ("symbol_missing_in_other", base_missing["symbol_missing"]),
    ):
        counts = (
            base_missing.loc[mask]
            .groupby("symbol", sort=False)
            .size()
        )
        diagnostics[column] = counts.reindex(diagnostics.index, fill_value=0)
    only_in_other = (
        merged.loc[merged["_source_match"].eq("right_only")]
        .groupby("symbol", sort=False)
        .size()
    )
    diagnostics["only_in_other"] = only_in_other.reindex(
        diagnostics.index,
        fill_value=0,
    )
    diagnostics = diagnostics.astype("int64")
    return merged.drop(columns="_source_match"), diagnostics
