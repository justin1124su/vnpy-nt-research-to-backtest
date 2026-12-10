"""Future-perturbation checks for point-in-time feature calculations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


@dataclass
class PerturbationReport:
    passed: bool
    per_cutoff: pd.DataFrame


def _result_frame(result: pd.DataFrame | pd.Series, keys: Sequence[str]) -> pd.DataFrame:
    if isinstance(result, pd.Series):
        name = result.name or "value"
        frame = result.rename(name).to_frame()
    elif isinstance(result, pd.DataFrame):
        frame = result.copy()
    else:
        raise TypeError("compute must return a pandas DataFrame or Series")
    index_keys = [name for name in frame.index.names if name in keys and name not in frame.columns]
    if index_keys:
        frame = frame.reset_index(level=index_keys)
    missing = set(keys).difference(frame.columns)
    if missing:
        raise ValueError(f"compute result is missing key columns: {', '.join(sorted(missing))}")
    return frame.reset_index(drop=True)


def _cutoff_timestamp(value: pd.Timestamp | str) -> pd.Timestamp:
    return pd.Timestamp(pd.to_datetime(value, utc=True))


def perturbation_test(
    compute: Callable[[pd.DataFrame], pd.DataFrame | pd.Series],
    df: pd.DataFrame,
    cutoffs: Sequence[pd.Timestamp | str],
    *,
    time_col: str = "datetime",
    keys: tuple[str, ...] = ("datetime", "vt_symbol"),
    columns: tuple[str, ...] = ("open", "high", "low", "close", "vwap"),
    factor: float = 10.0,
    atol: float = 1e-10,
    rtol: float = 1e-8,
) -> PerturbationReport:
    """Perturb future prices and compare all computed numeric outputs through each cutoff."""
    if len(cutoffs) == 0:
        raise ValueError("at least one cutoff is required")
    if time_col not in df.columns:
        raise ValueError(f"input is missing time column: {time_col}")
    if time_col not in keys:
        raise ValueError("keys must include time_col")
    if set(keys).difference(df.columns):
        raise ValueError("input must contain all key columns")

    input_times = pd.to_datetime(df[time_col], utc=True, errors="raise")
    reports: list[dict[str, object]] = []
    for cutoff_value in cutoffs:
        cutoff = _cutoff_timestamp(cutoff_value)
        perturbed = df.copy()
        future = input_times.gt(cutoff)
        rows_perturbed = int(future.sum())
        if rows_perturbed == 0:
            raise ValueError(f"cutoff {cutoff.isoformat()} perturbed no input rows")
        for column in columns:
            if column in perturbed and is_numeric_dtype(perturbed[column]):
                perturbed.loc[future, column] *= factor

        original = _result_frame(compute(df.copy()), keys)
        changed = _result_frame(compute(perturbed), keys)
        filtered_results = []
        for result in (original, changed):
            if time_col not in result.columns:
                raise ValueError(f"compute result is missing time column: {time_col}")
            result["_compare_time"] = pd.to_datetime(
                result[time_col],
                utc=True,
                errors="raise",
            )
            result = result.loc[~result["_compare_time"].gt(cutoff)].reset_index(drop=True)
            if result.duplicated(list(keys)).any():
                raise ValueError("compute result must have unique rows for keys")
            filtered_results.append(result)
        original, changed = filtered_results
        if original.empty and changed.empty:
            raise ValueError(f"cutoff {cutoff.isoformat()} compared no output rows")
        left_columns = {
            column
            for column in original.columns
            if column not in keys
            and column != "_compare_time"
            and is_numeric_dtype(original[column])
        }
        right_columns = {
            column
            for column in changed.columns
            if column not in keys
            and column != "_compare_time"
            and is_numeric_dtype(changed[column])
        }
        numeric_columns = sorted(left_columns | right_columns)
        merged = original.merge(
            changed,
            on=list(keys),
            how="outer",
            suffixes=("_original", "_perturbed"),
            indicator=True,
            validate="one_to_one",
        )
        mismatch = merged["_merge"].ne("both").to_numpy(copy=True)
        first_columns = np.full(len(merged), None, dtype=object)
        first_columns[mismatch] = "<row_missing>"
        matching_rows = ~mismatch
        for column in numeric_columns:
            left_name = f"{column}_original" if column in left_columns else None
            right_name = f"{column}_perturbed" if column in right_columns else None
            if left_name is None or right_name is None:
                differs = matching_rows.copy()
            else:
                left_values = merged[left_name].to_numpy(dtype=np.float64, na_value=np.nan)
                right_values = merged[right_name].to_numpy(dtype=np.float64, na_value=np.nan)
                both_nan = np.isnan(left_values) & np.isnan(right_values)
                differs = ~(np.isclose(left_values, right_values, atol=atol, rtol=rtol) | both_nan)
                differs &= matching_rows
            mismatch |= differs
            first_columns[differs & pd.isna(first_columns)] = column

        merged["_sort_time"] = pd.to_datetime(merged[time_col], utc=True, errors="coerce")
        ordering = ["_sort_time", *[key for key in keys if key != time_col]]
        merged = merged.assign(_mismatch=mismatch, _first_column=first_columns).sort_values(
            ordering,
            kind="stable",
            na_position="last",
        )
        bad_rows = merged.loc[merged["_mismatch"]]
        first = bad_rows.iloc[0] if not bad_rows.empty else None
        first_ts = None
        first_column = None
        if first is not None:
            timestamp = first["_sort_time"]
            first_ts = timestamp.isoformat() if pd.notna(timestamp) else None
            first_column = first["_first_column"]
        reports.append(
            {
                "cutoff": cutoff,
                "rows_perturbed": rows_perturbed,
                "rows_compared": len(merged),
                "mismatches": len(bad_rows),
                "first_mismatch_ts": first_ts,
                "first_mismatch_column": first_column,
            }
        )
    per_cutoff = pd.DataFrame(
        reports,
        columns=[
            "cutoff",
            "rows_perturbed",
            "rows_compared",
            "mismatches",
            "first_mismatch_ts",
            "first_mismatch_column",
        ],
    )
    return PerturbationReport(
        passed=bool(per_cutoff["mismatches"].eq(0).all()),
        per_cutoff=per_cutoff,
    )
