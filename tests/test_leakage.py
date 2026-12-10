from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from vnpy.alpha.dataset.utility import calculate_by_expression
from vnpy_nt.clean import clean_bars
from vnpy_nt.data import to_alpha_frame
from vnpy_nt.leakage import perturbation_test


def _frame() -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01", periods=12, freq="min")
    close = np.arange(12, dtype=float) + 100
    return pd.DataFrame(
        {
            "datetime": timestamps,
            "vt_symbol": "BTCUSDT.GLOBAL",
            "open": close - 0.5,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "vwap": close,
        }
    )


def test_rolling_mean_passes_future_perturbation() -> None:
    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame[["datetime", "vt_symbol"]].copy()
        result["feature"] = frame.groupby("vt_symbol")["close"].transform(
            lambda values: values.rolling(5).mean()
        )
        return result

    report = perturbation_test(
        compute,
        _frame(),
        [pd.Timestamp("2024-01-01 00:05")],
    )

    assert report.passed
    assert report.per_cutoff.loc[0, "rows_perturbed"] == 6
    assert report.per_cutoff.loc[0, "rows_compared"] == 6
    assert report.per_cutoff.loc[0, "mismatches"] == 0


@pytest.mark.parametrize(
    ("cutoff", "message"),
    [
        (pd.Timestamp("2024-01-01 00:11"), "perturbed no input rows"),
        (pd.Timestamp("2023-12-31"), "compared no output rows"),
    ],
)
def test_perturbation_rejects_cutoffs_without_a_check(cutoff, message) -> None:
    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame[["datetime", "vt_symbol"]].copy()
        result["feature"] = frame["close"]
        return result

    with pytest.raises(ValueError, match=message) as error:
        perturbation_test(compute, _frame(), [cutoff])

    assert cutoff.strftime("%Y-%m-%dT%H:%M:%S") in str(error.value)


def test_future_shift_fails_at_first_affected_cutoff_row() -> None:
    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame[["datetime", "vt_symbol"]].copy()
        result["future_close"] = frame.groupby("vt_symbol")["close"].shift(-1)
        return result

    report = perturbation_test(
        compute,
        _frame(),
        [pd.Timestamp("2024-01-01 00:05")],
    )
    row = report.per_cutoff.iloc[0]

    assert not report.passed
    assert row["mismatches"] == 1
    assert row["first_mismatch_ts"] == "2024-01-01T00:05:00+00:00"
    assert row["first_mismatch_column"] == "future_close"


def test_full_sample_zscore_fails_future_perturbation() -> None:
    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame[["datetime", "vt_symbol"]].copy()
        result["zscore"] = (frame["close"] - frame["close"].mean()) / frame["close"].std()
        return result

    report = perturbation_test(
        compute,
        _frame(),
        [pd.Timestamp("2024-01-01 00:05")],
    )

    assert not report.passed
    assert report.per_cutoff.loc[0, "mismatches"] > 0
    assert report.per_cutoff.loc[0, "first_mismatch_column"] == "zscore"


def test_vnpy_alpha_expression_accepts_to_alpha_frame_output() -> None:
    timestamps = pd.date_range("2024-01-01 00:01", periods=12, freq="min")
    close = np.arange(12, dtype=float) + 100
    raw = pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "ts": timestamps,
            "open": close - 0.5,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": 1.0,
            "quote_volume": close,
        }
    )
    cleaned, _ = clean_bars(raw)
    alpha_frame = to_alpha_frame(cleaned, "1m")

    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        return calculate_by_expression(
            pl.from_pandas(frame),
            "ts_mean(close, 5)",
        ).to_pandas()

    report = perturbation_test(
        compute,
        alpha_frame,
        [alpha_frame.loc[5, "datetime"]],
    )

    assert report.passed
    assert report.per_cutoff.loc[0, "rows_compared"] == 6
