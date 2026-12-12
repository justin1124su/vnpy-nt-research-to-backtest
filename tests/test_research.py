import json

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.stats import spearmanr
from vnpy.alpha.dataset.processor import (
    process_drop_na,
    process_replace_inf,
    process_robust_zscore_norm,
)
from vnpy_nt import _core
from vnpy_nt.research import (
    LgbAlphaPipeline,
    LinearAlphaPipeline,
    WalkForwardSplitter,
    factor_report,
)
from vnpy_nt.trials import read_trials


def test_splitter_purge_embargo_and_window_shapes() -> None:
    times = pd.date_range("2020-01-01", periods=40, freq="D")
    rolling = WalkForwardSplitter(
        train_len=12,
        test_len=4,
        step=4,
        label_horizon=2,
        embargo=1,
        min_train=8,
    ).split(times)
    expanding = WalkForwardSplitter(
        train_len=12,
        test_len=4,
        step=8,
        expanding=True,
        label_horizon=2,
        embargo=1,
        min_train=8,
    ).split(times)

    assert rolling
    assert all(fold.train_end_index + 2 + 1 == fold.test_start_index for fold in rolling)
    assert all(fold.train_end_index - fold.train_start_index == 12 for fold in rolling)
    assert all(fold.test_end_index - fold.test_start_index == 4 for fold in rolling)
    assert expanding[1].train_start_index == 0
    assert expanding[1].train_end_index > expanding[0].train_end_index
    assert not WalkForwardSplitter(
        train_len=10,
        test_len=5,
        label_horizon=2,
        embargo=2,
        min_train=10,
    ).split(times[:14])


def test_expanding_split_starts_at_min_train_and_rolling_at_train_len() -> None:
    times = pd.date_range("2024-01-01", periods=20, freq="D")
    expanding = WalkForwardSplitter(
        train_len=12,
        test_len=2,
        expanding=True,
        label_horizon=2,
        embargo=1,
        min_train=5,
    ).split(times)
    rolling = WalkForwardSplitter(
        train_len=12,
        test_len=2,
        label_horizon=2,
        embargo=1,
        min_train=5,
    ).split(times)

    assert expanding[0].test_start_index == 8
    assert expanding[0].train_end_index == 5
    assert rolling[0].test_start_index == 15


def test_factor_report_uses_average_ties_and_skips_invalid_dates() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    symbols = ["A", "B", "C", "D"]
    close_rows = []
    factor_rows = []
    for index, dt in enumerate(dates):
        for symbol_index, symbol in enumerate(symbols):
            close = 100 + symbol_index + index * (symbol_index + 1)
            close_rows.append({"datetime": dt, "vt_symbol": symbol, "close": close})
            factor_rows.append(
                {
                    "datetime": dt,
                    "vt_symbol": symbol,
                    "factor": [1, 1, 2, 3][symbol_index],
                }
            )
    report = factor_report(
        pl.from_pandas(pd.DataFrame(factor_rows)),
        pd.DataFrame(close_rows),
        horizon=1,
        n_quantiles=2,
    )

    assert len(report.daily_ic) == 2
    factor = pd.DataFrame(close_rows).merge(
        pd.DataFrame(factor_rows), on=["datetime", "vt_symbol"]
    )
    first_day = factor.loc[factor["datetime"] == dates[0]].sort_values("vt_symbol")
    first_day_returns = (
        pd.DataFrame(close_rows)
        .sort_values(["vt_symbol", "datetime"])
        .groupby("vt_symbol")["close"]
        .apply(lambda values: values.iloc[1] / values.iloc[0] - 1)
        .sort_index()
    )
    reference = spearmanr(
        first_day["factor"].to_numpy(),
        first_day_returns.loc[first_day["vt_symbol"]].to_numpy(),
    ).statistic
    assert np.isclose(report.daily_ic.iloc[0]["rank_ic"], reference)
    assert set(report.quantile_returns["quantile"]) == {1, 2}
    assert report.summary["rank_ic"]["positive_fraction"] == 1.0


def _linear_data(seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for day in pd.date_range("2022-01-01", periods=25, freq="D"):
        values = rng.normal(size=8)
        noise = rng.normal(scale=0.02, size=8)
        for index, value in enumerate(values):
            rows.append(
                {
                    "datetime": day,
                    "vt_symbol": f"S{index:02}",
                    "signal_feature": value,
                    "duplicate": value,
                    "noise": 0.0,
                    "label": 0.08 * value + noise[index],
                }
            )
    return pd.DataFrame(rows)


def _combination_data(
    periods: int = 25,
    n_symbols: int = 20,
    seed: int = 37,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for day in pd.date_range("2024-01-01", periods=periods, freq="D"):
        positive = rng.normal(size=n_symbols)
        negative = rng.normal(size=n_symbols)
        label = positive - negative + rng.normal(scale=0.1, size=n_symbols)
        for symbol_index in range(n_symbols):
            rows.append(
                {
                    "datetime": day,
                    "vt_symbol": f"S{symbol_index:02}",
                    "positive": positive[symbol_index],
                    "negative": negative[symbol_index],
                    "label": label[symbol_index],
                }
            )
    return pd.DataFrame(rows)


def _combination_pipeline(
    model: str,
    weight_window: int | None = None,
    min_obs: int = 10,
) -> LinearAlphaPipeline:
    return LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=20, test_len=5, min_train=20),
        model=model,
        corr_threshold=0.7,
        ic_min=0.01,
        weight_window=weight_window,
        min_obs=min_obs,
    )


def _direct_combination_fold(
    pipeline: LinearAlphaPipeline,
    frame: pd.DataFrame,
    features: list[str],
    train_periods: int = 20,
) -> tuple[pd.DataFrame, object]:
    dates = sorted(frame["datetime"].dropna().unique())
    train_dates = dates[:train_periods]
    train = frame.loc[frame["datetime"].isin(train_dates)].copy()
    test = frame.loc[~frame["datetime"].isin(train_dates)].copy()
    fold = pipeline.splitter.split(dates)[0]
    signals, result = pipeline._fit_predict_fold(
        train,
        test,
        features,
        "label",
        fold,
        dates,
    )
    return signals, result


def _hand_combination_weights(
    frame: pd.DataFrame,
    fold,
    features: list[str],
    model: str,
    weight_window: int | None,
    min_obs: int,
) -> dict[str, float]:
    train = frame.loc[frame["datetime"] <= fold.train_end].dropna(subset=["label"])
    dates = sorted(train["datetime"].dropna().unique())
    if weight_window is not None:
        dates = dates[-weight_window:]
    window = train.loc[train["datetime"].isin(dates)]
    raw_weights = {}
    for feature in features:
        rank_ics = []
        factor_returns = []
        for _, day in window.groupby("datetime", sort=True):
            rank_ic = spearmanr(day[feature], day["label"]).statistic
            if np.isfinite(rank_ic):
                rank_ics.append(float(rank_ic))
            z = np.asarray(
                _core.cs_rank_standardize(
                    [0] * len(day),
                    day[feature].to_numpy(dtype=float).tolist(),
                )
            )
            denominator = np.abs(z).sum()
            if denominator > 0:
                factor_returns.append(
                    float(np.dot(z, day["label"].to_numpy(dtype=float)) / denominator)
                )

        rank_ic_mean = float(np.mean(rank_ics)) if rank_ics else float("nan")
        rank_ic_std = float(np.std(rank_ics, ddof=1)) if len(rank_ics) > 1 else float("nan")
        return_mean = float(np.mean(factor_returns)) if factor_returns else float("nan")
        return_std = (
            float(np.std(factor_returns, ddof=1)) if len(factor_returns) > 1 else float("nan")
        )
        if model == "equal":
            raw_weight = (
                float(np.sign(rank_ic_mean))
                if len(rank_ics) >= min_obs and np.isfinite(rank_ic_mean)
                else 0.0
            )
        elif model == "rank_ic":
            raw_weight = (
                rank_ic_mean if len(rank_ics) >= min_obs and np.isfinite(rank_ic_mean) else 0.0
            )
        elif model == "icir":
            raw_weight = (
                rank_ic_mean / rank_ic_std
                if len(rank_ics) >= min_obs
                and np.isfinite(rank_ic_mean)
                and np.isfinite(rank_ic_std)
                and rank_ic_std > 0
                else 0.0
            )
        else:
            raw_weight = (
                return_mean / return_std
                if len(factor_returns) >= min_obs
                and np.isfinite(return_mean)
                and np.isfinite(return_std)
                and return_std > 0
                else 0.0
            )
        raw_weights[feature] = float(raw_weight)

    absolute_total = sum(abs(weight) for weight in raw_weights.values())
    if absolute_total == 0:
        return dict.fromkeys(raw_weights, 0.0)
    return {feature: weight / absolute_total for feature, weight in raw_weights.items()}


def _nonlinear_data(
    periods: int = 160,
    n_symbols: int = 32,
    seed: int = 19,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=(periods, n_symbols))
    x2 = rng.normal(size=(periods, n_symbols))
    labels = (
        np.abs(x1)
        - np.abs(x1).mean(axis=1, keepdims=True)
        + rng.normal(scale=0.02, size=(periods, n_symbols))
    )
    closes = np.empty_like(labels)
    closes[0] = np.linspace(50.0, 100.0, n_symbols)
    for day_index in range(1, periods):
        closes[day_index] = closes[day_index - 1] * (
            1 + labels[day_index - 1] * 0.02
        )

    rows = []
    dates = pd.date_range("2022-01-01", periods=periods, freq="D")
    for day_index, day in enumerate(dates):
        for symbol_index in range(n_symbols):
            rows.append(
                {
                    "datetime": day,
                    "vt_symbol": f"S{symbol_index:02}",
                    "x1": x1[day_index, symbol_index],
                    "x2": x2[day_index, symbol_index],
                    "label": labels[day_index, symbol_index],
                    "close": closes[day_index, symbol_index],
                }
            )
    return pd.DataFrame(rows)


def _rank_ic_mean(signals: pd.DataFrame, data: pd.DataFrame) -> float:
    report = factor_report(
        signals.rename(columns={"signal": "factor"}),
        data[["datetime", "vt_symbol", "close"]],
        horizon=1,
        n_quantiles=5,
    )
    return report.summary["rank_ic"]["mean"]


def _lgb_test_params() -> dict[str, object]:
    return {
        "num_threads": 1,
        "min_data_in_leaf": 20,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
    }


def test_linear_pipeline_is_fold_local_and_deduplicates_features() -> None:
    frame = _linear_data()
    splitter = WalkForwardSplitter(
        train_len=20,
        test_len=5,
        step=5,
        label_horizon=0,
        min_train=10,
    )
    pipeline = LinearAlphaPipeline(
        model="ols",
        corr_threshold=0.9,
        ic_min=0.01,
        splitter=splitter,
    )
    baseline = pipeline.run(frame, ["signal_feature", "duplicate", "noise"])
    polluted = frame.copy()
    test_start = baseline.folds[0].fold.test_start
    mask = polluted["datetime"] >= test_start
    polluted.loc[mask, ["signal_feature", "duplicate", "noise", "label"]] = 1e6
    changed = pipeline.run(polluted, ["signal_feature", "duplicate", "noise"])

    assert len(baseline.folds) == 1
    assert baseline.folds[0].selected_features == ["signal_feature"]
    assert baseline.folds[0].selected_features == changed.folds[0].selected_features
    assert baseline.folds[0].coefficients == changed.folds[0].coefficients
    assert baseline.folds[0].factor_stats == {}
    changed_weight_config = LinearAlphaPipeline(
        model="ols",
        corr_threshold=0.9,
        ic_min=0.01,
        splitter=splitter,
        weight_window=2,
        min_obs=2,
    ).run(frame, ["signal_feature", "duplicate", "noise"])
    pd.testing.assert_frame_equal(baseline.signals, changed_weight_config.signals)
    assert baseline.folds[0].coefficients == changed_weight_config.folds[0].coefficients
    signal_and_label = baseline.signals.merge(
        frame[["datetime", "vt_symbol", "label"]],
        on=["datetime", "vt_symbol"],
    )
    daily_rank_ic = signal_and_label.groupby("datetime").apply(
        lambda group: group["signal"].corr(group["label"], method="spearman"),
        include_groups=False,
    )
    assert daily_rank_ic.mean() > 0


def test_linear_equal_combination_uses_signed_rank_ic_weights() -> None:
    frame = _combination_data()
    result = _combination_pipeline("equal").run(frame, ["positive", "negative"])
    fold = result.folds[0]

    assert set(fold.selected_features) == {"positive", "negative"}
    assert fold.factor_stats["positive"]["rank_ic_mean"] > 0
    assert fold.factor_stats["negative"]["rank_ic_mean"] < 0
    assert fold.coefficients["intercept"] == 0.0
    assert fold.coefficients["positive"] == pytest.approx(0.5)
    assert fold.coefficients["negative"] == pytest.approx(-0.5)


@pytest.mark.parametrize("model", ["rank_ic", "icir", "sharpe"])
def test_linear_combination_weights_match_daily_reference(model: str) -> None:
    frame = _combination_data()
    pipeline = _combination_pipeline(model, weight_window=18, min_obs=10)
    result = pipeline.run(frame, ["positive", "negative"])
    fold = result.folds[0]
    assert pipeline._trial_init_params["weight_window"] == 18
    assert pipeline._trial_init_params["min_obs"] == 10
    expected = _hand_combination_weights(
        frame,
        fold.fold,
        fold.selected_features,
        model,
        weight_window=18,
        min_obs=10,
    )

    assert set(fold.selected_features) == {"positive", "negative"}
    for feature in fold.selected_features:
        assert fold.coefficients[feature] == pytest.approx(
            expected[feature],
            rel=1e-12,
            abs=1e-12,
        )
        assert fold.factor_stats[feature]["n_days"] == 18
        assert np.isfinite(fold.factor_stats[feature]["rank_ic_mean"])
        assert np.isfinite(fold.factor_stats[feature]["ret_mean"])


def test_linear_icir_penalizes_higher_daily_ic_variance() -> None:
    dates = pd.date_range("2024-01-01", periods=21, freq="D")
    stable_pairs = ([1, 0, 2, 3, 4], [1, 2, 0, 3, 4])
    variable_pairs = ([0, 1, 2, 3, 4], [2, 1, 0, 3, 4])
    rows = []
    for day_index, day in enumerate(dates[:20]):
        stable = stable_pairs[day_index % 2]
        variable = variable_pairs[day_index % 2]
        for symbol_index in range(5):
            rows.append(
                {
                    "datetime": day,
                    "vt_symbol": f"S{symbol_index}",
                    "stable": stable[symbol_index],
                    "variable": variable[symbol_index],
                    "label": symbol_index,
                }
            )
    for symbol_index in range(5):
        rows.append(
            {
                "datetime": dates[20],
                "vt_symbol": f"S{symbol_index}",
                "stable": float(symbol_index),
                "variable": float(symbol_index),
                "label": float(symbol_index),
            }
        )
    frame = pd.DataFrame(rows)
    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=20, test_len=1, min_train=20),
        model="icir",
        weight_window=20,
        min_obs=20,
    )
    _, fold = _direct_combination_fold(
        pipeline,
        frame,
        ["stable", "variable"],
    )

    stable_stats = fold.factor_stats["stable"]
    variable_stats = fold.factor_stats["variable"]
    assert stable_stats["rank_ic_mean"] == pytest.approx(0.8)
    assert variable_stats["rank_ic_mean"] == pytest.approx(0.8)
    assert variable_stats["rank_ic_std"] > stable_stats["rank_ic_std"]
    assert abs(fold.coefficients["stable"]) > abs(fold.coefficients["variable"])


@pytest.mark.parametrize(
    ("model", "ratio_key", "std_key"),
    [("icir", "icir", "rank_ic_std"), ("sharpe", "sharpe", "ret_std")],
)
def test_linear_ratio_weights_zero_for_constant_daily_statistics(
    model: str,
    ratio_key: str,
    std_key: str,
) -> None:
    dates = pd.date_range("2024-01-01", periods=25, freq="D")
    rows = [
        {
            "datetime": day,
            "vt_symbol": f"S{symbol_index}",
            "feature": float(symbol_index),
            "label": float(symbol_index),
        }
        for day in dates
        for symbol_index in range(5)
    ]
    frame = pd.DataFrame(rows)
    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=20, test_len=5, min_train=20),
        model=model,
        weight_window=20,
        min_obs=20,
    )
    result = pipeline.run(frame, ["feature"])
    fold = result.folds[0]
    stats = fold.factor_stats["feature"]

    assert fold.selected_features == ["feature"]
    assert stats[std_key] == 0.0
    assert np.isnan(stats[ratio_key])
    assert fold.coefficients["feature"] == 0.0


def test_linear_sharpe_weights_and_signals_are_invariant_to_label_scale() -> None:
    frame = _combination_data()
    baseline = _combination_pipeline("sharpe", weight_window=18, min_obs=10).run(
        frame,
        ["positive", "negative"],
    )
    scaled_frame = frame.copy()
    scaled_frame["label"] *= 1e-14
    scaled = _combination_pipeline("sharpe", weight_window=18, min_obs=10).run(
        scaled_frame,
        ["positive", "negative"],
    )

    baseline_fold = baseline.folds[0]
    scaled_fold = scaled.folds[0]
    features = baseline_fold.selected_features
    baseline_weights = np.asarray(
        [baseline_fold.coefficients[feature] for feature in features],
        dtype=float,
    )
    scaled_weights = np.asarray(
        [scaled_fold.coefficients[feature] for feature in features],
        dtype=float,
    )
    assert set(features) == {"positive", "negative"}
    assert np.all(baseline_weights != 0)
    assert np.all(scaled_weights != 0)
    assert np.max(np.abs(scaled_weights - baseline_weights)) <= 1e-9 * np.max(
        np.abs(baseline_weights)
    )

    baseline_signals = baseline.signals["signal"].to_numpy(dtype=float)
    scaled_signals = scaled.signals["signal"].to_numpy(dtype=float)
    assert np.max(np.abs(baseline_signals)) > 0
    assert np.max(np.abs(scaled_signals - baseline_signals)) <= 1e-9 * np.max(
        np.abs(baseline_signals)
    )


def test_linear_combination_weight_window_limits_training_statistics() -> None:
    frame = _combination_data()
    pipeline = _combination_pipeline("rank_ic", weight_window=10, min_obs=5)
    _, baseline = _direct_combination_fold(pipeline, frame, ["positive", "negative"])
    dates = sorted(frame["datetime"].unique())

    changed_before = frame.copy()
    before_window = changed_before["datetime"].isin(dates[:10])
    changed_before.loc[before_window, ["positive", "negative", "label"]] = 1e6
    _, before_result = _direct_combination_fold(
        pipeline,
        changed_before,
        ["positive", "negative"],
    )
    assert baseline.coefficients == before_result.coefficients

    changed_inside = frame.copy()
    inside_window = changed_inside["datetime"].isin(dates[10:20])
    changed_inside.loc[inside_window, "label"] = -changed_inside.loc[inside_window, "positive"]
    _, inside_result = _direct_combination_fold(
        pipeline,
        changed_inside,
        ["positive", "negative"],
    )
    assert not np.allclose(
        [
            baseline.coefficients["positive"],
            baseline.coefficients["negative"],
        ],
        [
            inside_result.coefficients["positive"],
            inside_result.coefficients["negative"],
        ],
    )


def test_linear_combination_window_uses_fold_dates_with_missing_labels() -> None:
    frame = _combination_data()
    pipeline = _combination_pipeline("rank_ic", weight_window=10, min_obs=5)
    dates = sorted(frame["datetime"].unique())
    fold = pipeline.splitter.split(dates)[0]

    train = frame.loc[frame["datetime"].isin(dates[:20])].copy()
    train.loc[train["datetime"].isin(dates[18:20]), "label"] = np.nan
    train = train.dropna(subset=["label"])
    test = frame.loc[frame["datetime"].isin(dates[20:])].copy()
    _, baseline = pipeline._fit_predict_fold(
        train,
        test,
        ["positive", "negative"],
        "label",
        fold,
        dates,
    )

    changed = frame.copy()
    changed.loc[changed["datetime"].eq(dates[9]), "label"] = -changed.loc[
        changed["datetime"].eq(dates[9]), "positive"
    ]
    changed_train = changed.loc[changed["datetime"].isin(dates[:20])].copy()
    changed_train.loc[changed_train["datetime"].isin(dates[18:20]), "label"] = np.nan
    changed_train = changed_train.dropna(subset=["label"])
    _, changed_fold = pipeline._fit_predict_fold(
        changed_train,
        test,
        ["positive", "negative"],
        "label",
        fold,
        dates,
    )

    assert baseline.coefficients == changed_fold.coefficients


def test_linear_combination_predictions_are_independent_of_test_labels() -> None:
    frame = _combination_data()
    pipeline = _combination_pipeline("rank_ic", weight_window=15, min_obs=10)
    baseline_signals, baseline = _direct_combination_fold(
        pipeline,
        frame,
        ["positive", "negative"],
    )
    changed = frame.copy()
    test_dates = sorted(frame["datetime"].unique())[20:]
    test_mask = changed["datetime"].isin(test_dates)
    changed.loc[test_mask, "label"] = np.arange(test_mask.sum(), dtype=float) * 1e6
    changed_signals, changed_fold = _direct_combination_fold(
        pipeline,
        changed,
        ["positive", "negative"],
    )

    pd.testing.assert_frame_equal(baseline_signals, changed_signals)
    assert baseline.coefficients == changed_fold.coefficients


def test_linear_combination_min_obs_and_empty_features_return_zero_signals() -> None:
    frame = _combination_data()
    pipeline = _combination_pipeline("rank_ic", min_obs=21)
    signals, fold = _direct_combination_fold(
        pipeline,
        frame,
        ["positive", "negative"],
    )

    assert fold.coefficients["positive"] == 0.0
    assert fold.coefficients["negative"] == 0.0
    assert signals["signal"].eq(0.0).all()

    empty_signals, empty_fold = _direct_combination_fold(pipeline, frame, [])
    assert empty_fold.coefficients == {"intercept": 0.0}
    assert empty_signals["signal"].eq(0.0).all()


def test_linear_combination_sparse_factor_cannot_screen_out_a_usable_factor() -> None:
    frame = pd.DataFrame(
        [
            (day, f"S{i}", i if day.day in (1, 4) else np.nan, rank, i)
            for day in pd.date_range("2024-01-01", periods=4)
            for i, rank in enumerate([0, 1, 2, 4, 3])
        ],
        columns=["datetime", "vt_symbol", "sparse", "usable", "label"],
    )
    result = LinearAlphaPipeline(
        WalkForwardSplitter(3, 1), model="rank_ic", min_obs=2,
    ).run(frame, ["sparse", "usable"])
    fold = result.folds[0]

    assert fold.rank_ic["sparse"] > fold.rank_ic["usable"]
    assert fold.selected_features == ["usable"]
    assert fold.coefficients["usable"] == 1.0
    assert result.signals["signal"].ne(0).any()


def test_linear_combination_screen_ignores_rows_with_all_factors_missing() -> None:
    frame = pd.DataFrame(
        [
            (day, f"S{i}", a, b, label)
            for day, rows in zip(
                pd.date_range("2024-01-01", periods=4),
                [
                    [(3, 2, 0), (0, 0, 3), (1, 1, 1), (2, 3, 2)],
                    [(0, 1, 1), (3, 3, 0), (1, 2, 2), (2, 0, 3)],
                    [(1, 1, 2), (0, 0, 1), (2, 3, 3), (3, 2, 0)],
                    [(0, 1, 3), (3, 0, 1), (1, 2, 2), (2, 3, 0)],
                ],
                strict=True,
            )
            for i, (a, b, label) in enumerate(rows)
        ],
        columns=["datetime", "vt_symbol", "a", "b", "label"],
    )
    outside = frame.loc[frame["vt_symbol"].eq("S0")].assign(vt_symbol="outside", a=np.nan, b=np.nan)
    pipeline = LinearAlphaPipeline(
        WalkForwardSplitter(3, 1), model="rank_ic", min_obs=2,
    )
    baseline = pipeline.run(frame, ["a", "b"])
    extended = pipeline.run(pd.concat([frame, outside], ignore_index=True), ["a", "b"])

    assert baseline.folds[0].selected_features == ["a", "b"]
    assert extended.folds[0].selected_features == baseline.folds[0].selected_features
    assert extended.folds[0].coefficients == baseline.folds[0].coefficients
    eligible = extended.signals.loc[extended.signals["vt_symbol"].ne("outside")]
    pd.testing.assert_frame_equal(eligible.reset_index(drop=True), baseline.signals)


def test_linear_combination_signal_uses_weighted_daily_ranks_and_keeps_nan_rows() -> None:
    frame = _combination_data()
    dates = sorted(frame["datetime"].unique())
    missing = frame["datetime"].eq(dates[20]) & frame["vt_symbol"].eq("S00")
    frame.loc[missing, "positive"] = np.nan
    pipeline = _combination_pipeline("rank_ic", weight_window=15, min_obs=10)
    signals, fold = _direct_combination_fold(
        pipeline,
        frame,
        ["positive", "negative"],
    )
    test = frame.loc[frame["datetime"].isin(dates[20:])]
    expected = []
    for _, day in test.groupby("datetime", sort=True):
        day_signal = np.zeros(len(day), dtype=float)
        for feature in ("positive", "negative"):
            values = day[feature].to_numpy(dtype=float)
            finite = np.isfinite(values)
            standardized = np.zeros(len(day), dtype=float)
            if finite.any():
                standardized[finite] = _core.cs_rank_standardize(
                    [0] * int(finite.sum()),
                    values[finite].tolist(),
                )
            day_signal += fold.coefficients[feature] * standardized
        expected.extend(day_signal.tolist())

    assert len(signals) == len(test)
    assert np.isfinite(signals["signal"]).all()
    np.testing.assert_allclose(signals["signal"], expected)


def test_linear_combination_nan_rows_do_not_change_weights_or_finite_signals() -> None:
    frame = _combination_data()
    pipeline = _combination_pipeline("sharpe", weight_window=15, min_obs=10)
    baseline_signals, baseline_fold = _direct_combination_fold(
        pipeline,
        frame,
        ["positive", "negative"],
    )
    dates = sorted(frame["datetime"].unique())
    extra_rows = [
        {
            "datetime": day,
            "vt_symbol": f"N{symbol_index:02}",
            "positive": np.nan,
            "negative": np.nan,
            "label": 1e6 + symbol_index,
        }
        for day in dates
        for symbol_index in range(3)
    ]
    extended = pd.concat([frame, pd.DataFrame(extra_rows)], ignore_index=True)
    extended_signals, extended_fold = _direct_combination_fold(
        pipeline,
        extended,
        ["positive", "negative"],
    )

    baseline_weights = np.asarray(
        [baseline_fold.coefficients[name] for name in baseline_fold.selected_features]
    )
    extended_weights = np.asarray(
        [extended_fold.coefficients[name] for name in baseline_fold.selected_features]
    )
    assert np.any(baseline_weights != 0.0)
    np.testing.assert_allclose(extended_weights, baseline_weights, rtol=1e-12, atol=1e-12)

    baseline_finite = baseline_signals.loc[
        baseline_signals["vt_symbol"].str.startswith("S")
    ].reset_index(drop=True)
    extended_finite = extended_signals.loc[
        extended_signals["vt_symbol"].str.startswith("S")
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(extended_finite, baseline_finite)


@pytest.mark.parametrize(
    "params",
    [
        {"min_obs": 1},
        {"min_obs": 2.0},
        {"min_obs": True},
        {"weight_window": 1},
        {"weight_window": 19, "min_obs": 20},
        {"weight_window": 2.0},
    ],
)
def test_linear_combination_window_validation(params: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LinearAlphaPipeline(None, **params)


@pytest.mark.parametrize("with_trials_log", [False, True])
def test_linear_pipeline_handles_overlapping_test_windows(
    tmp_path,
    monkeypatch,
    with_trials_log: bool,
) -> None:
    monkeypatch.delenv("VNPY_NT_TRIALS_LOG", raising=False)
    log_path = tmp_path / "overlap.csv"
    pipeline = LinearAlphaPipeline(
        model="ols",
        ic_min=0,
        splitter=WalkForwardSplitter(
            train_len=10,
            test_len=6,
            step=3,
            label_horizon=0,
            min_train=8,
        ),
    )

    result = pipeline.run(
        _linear_data(),
        ["signal_feature"],
        trials_log=log_path if with_trials_log else None,
    )

    assert result.signals.duplicated(["datetime", "vt_symbol"]).any()
    if with_trials_log:
        rows = read_trials(log_path)
        assert len(rows) == 1
        assert rows.iloc[0]["kind"] == "linear_alpha_pipeline"
        assert json.loads(rows.iloc[0]["metrics_json"])["fold_count"] > 1
    else:
        assert not log_path.exists()


def test_lgb_pipeline_learns_nonlinear_cross_sectional_signal() -> None:
    frame = _nonlinear_data()
    splitter = WalkForwardSplitter(
        train_len=80,
        test_len=20,
        step=20,
        label_horizon=1,
        min_train=60,
    )
    lgb_result = LgbAlphaPipeline(
        splitter,
        params=_lgb_test_params(),
        num_boost_round=120,
    ).run(frame, ["x1", "x2"])
    linear_result = LinearAlphaPipeline(
        splitter,
        ic_min=0,
    ).run(frame, ["x1", "x2"])

    assert _rank_ic_mean(lgb_result.signals, frame) > 0.3
    assert abs(_rank_ic_mean(linear_result.signals, frame)) < 0.1


def test_lgb_pipeline_does_not_leak_test_rows_into_fold_fit() -> None:
    frame = _nonlinear_data(periods=110, n_symbols=24)
    pipeline = LgbAlphaPipeline(
        WalkForwardSplitter(
            train_len=50,
            test_len=20,
            step=20,
            label_horizon=1,
            min_train=30,
        ),
        params=_lgb_test_params(),
        num_boost_round=40,
    )
    baseline = pipeline.run(frame, ["x1", "x2"])
    first_fold = baseline.folds[0]
    changed = frame.copy()
    test_rows = changed["datetime"].between(
        first_fold.fold.test_start,
        first_fold.fold.test_end,
    )
    changed.loc[test_rows, ["x1", "x2", "label"]] = 1e6
    changed_result = pipeline.run(changed, ["x1", "x2"])

    assert first_fold.best_iteration == changed_result.folds[0].best_iteration
    assert first_fold.feature_importance == changed_result.folds[0].feature_importance


def test_lgb_feature_screen_ignores_internal_validation_labels() -> None:
    frame = _nonlinear_data(periods=110, n_symbols=24)
    splitter = WalkForwardSplitter(
        train_len=50,
        test_len=20,
        step=20,
        label_horizon=1,
        min_train=30,
    )
    pipeline = LgbAlphaPipeline(
        splitter,
        params=_lgb_test_params(),
        num_boost_round=30,
        early_stopping_rounds=5,
        valid_len=8,
        feature_screen=True,
        ic_min=0,
    )
    baseline = pipeline.run(frame, ["x1", "x2"])
    first_fold = baseline.folds[0]
    times = sorted(frame["datetime"].unique())
    valid_times = times[
        first_fold.fold.train_end_index - pipeline.valid_len :
        first_fold.fold.train_end_index
    ]
    changed = frame.copy()
    valid_rows = changed["datetime"].isin(valid_times)
    changed.loc[valid_rows, "label"] = -changed.loc[valid_rows, "x1"] * 5
    changed_result = pipeline.run(changed, ["x1", "x2"])

    assert first_fold.selected_features == changed_result.folds[0].selected_features
    assert first_fold.rank_ic == changed_result.folds[0].rank_ic


def test_lgb_pipeline_handles_processor_dropping_every_test_row() -> None:
    frame = _nonlinear_data(periods=60, n_symbols=16)
    test_start = sorted(frame["datetime"].unique())[40]

    def drop_test_rows(data: pd.DataFrame) -> pd.DataFrame:
        return data.loc[data["datetime"] < test_start]

    result = LgbAlphaPipeline(
        WalkForwardSplitter(train_len=40, test_len=20, min_train=30),
        params=_lgb_test_params(),
        num_boost_round=12,
        processors=[drop_test_rows],
    ).run(frame, ["x1", "x2"])

    assert result.signals.empty
    assert result.signals.columns.tolist() == ["datetime", "vt_symbol", "signal"]
    assert result.folds[0].best_iteration == 12


def test_lgb_internal_validation_is_purged_from_inner_training() -> None:
    frame = _nonlinear_data(periods=130, n_symbols=20)
    splitter = WalkForwardSplitter(
        train_len=40,
        test_len=20,
        step=20,
        label_horizon=2,
        embargo=1,
        min_train=30,
    )
    result = LgbAlphaPipeline(
        splitter,
        params=_lgb_test_params(),
        num_boost_round=30,
        early_stopping_rounds=5,
        valid_len=5,
    ).run(frame, ["x1", "x2"])
    time_index = {
        pd.Timestamp(value): index
        for index, value in enumerate(sorted(frame["datetime"].unique()))
    }

    assert result.folds
    for fold_result in result.folds:
        inner_end = time_index[pd.Timestamp(fold_result.inner_train_end)]
        valid_start = time_index[pd.Timestamp(fold_result.valid_start)]
        outer_train_end = time_index[pd.Timestamp(fold_result.fold.train_end)]
        assert valid_start - inner_end == 4
        assert valid_start <= outer_train_end


def test_lgb_validation_boundaries_use_global_times_with_missing_labels() -> None:
    frame = _nonlinear_data(periods=130, n_symbols=20)
    splitter = WalkForwardSplitter(
        train_len=40,
        test_len=20,
        step=20,
        label_horizon=2,
        embargo=1,
        min_train=30,
    )
    times = sorted(frame["datetime"].unique())
    fold = splitter.split(times)[0]
    last_train_time = times[fold.train_end_index - 1]
    frame.loc[frame["datetime"].eq(last_train_time), "label"] = np.nan

    result = LgbAlphaPipeline(
        splitter,
        params=_lgb_test_params(),
        num_boost_round=20,
        early_stopping_rounds=5,
        valid_len=5,
    ).run(frame, ["x1", "x2"])
    first_fold = result.folds[0]
    valid_start_index = fold.train_end_index - 5
    inner_train_end_index = valid_start_index - splitter.label_horizon - splitter.embargo - 1

    assert pd.Timestamp(first_fold.valid_start) == pd.Timestamp(times[valid_start_index])
    assert pd.Timestamp(first_fold.inner_train_end) == pd.Timestamp(
        times[inner_train_end_index]
    )


def test_lgb_validation_allows_inner_train_shorter_than_valid() -> None:
    frame = _nonlinear_data(periods=35, n_symbols=16)
    times = sorted(frame["datetime"].unique())
    splitter = WalkForwardSplitter(
        train_len=8,
        test_len=10,
        step=10,
        label_horizon=1,
        min_train=8,
    )
    result = LgbAlphaPipeline(
        splitter,
        params={**_lgb_test_params(), "min_data_in_leaf": 1},
        num_boost_round=10,
        early_stopping_rounds=3,
        valid_len=5,
    ).run(frame, ["x1", "x2"])

    assert result.folds
    assert pd.Timestamp(result.folds[0].inner_train_end) == pd.Timestamp(times[1])
    assert pd.Timestamp(result.folds[0].valid_start) == pd.Timestamp(times[3])


def test_lgb_fixed_rounds_are_reproducible_and_predict_nan_features() -> None:
    frame = _nonlinear_data(periods=90, n_symbols=16)
    splitter = WalkForwardSplitter(
        train_len=40,
        test_len=20,
        step=20,
        min_train=20,
    )
    frame.loc[
        (frame["datetime"] == sorted(frame["datetime"].unique())[40])
        & frame["vt_symbol"].eq("S00"),
        "x1",
    ] = np.nan
    pipeline = LgbAlphaPipeline(
        splitter,
        params=_lgb_test_params(),
        num_boost_round=25,
    )

    first = pipeline.run(frame, ["x1", "x2"])
    second = pipeline.run(frame, ["x1", "x2"])
    expected_rows = frame["datetime"].isin(
        [
            timestamp
            for fold in first.folds
            for timestamp in sorted(frame["datetime"].unique())[
                fold.fold.test_start_index : fold.fold.test_end_index
            ]
        ]
    ).sum()
    first_test_time = first.folds[0].fold.test_start

    pd.testing.assert_frame_equal(first.signals, second.signals)
    assert all(fold.best_iteration == 25 for fold in first.folds)
    assert len(first.signals) == expected_rows
    assert np.isfinite(
        first.signals.loc[
            first.signals["datetime"].eq(first_test_time)
            & first.signals["vt_symbol"].eq("S00"),
            "signal",
        ].iloc[0]
    )


def test_lgb_feature_screen_drops_identical_feature() -> None:
    frame = _nonlinear_data(periods=100, n_symbols=20)
    frame["x1_copy"] = frame["x1"]
    result = LgbAlphaPipeline(
        WalkForwardSplitter(train_len=50, test_len=20, min_train=30),
        params=_lgb_test_params(),
        num_boost_round=20,
        feature_screen=True,
        corr_threshold=0.7,
        ic_min=0,
    ).run(frame, ["x1", "x1_copy", "x2"])

    assert result.folds[0].selected_features
    assert "x1" in result.folds[0].selected_features
    assert "x1_copy" not in result.folds[0].selected_features

    empty_result = LgbAlphaPipeline(
        WalkForwardSplitter(train_len=50, test_len=20, min_train=30),
        params=_lgb_test_params(),
        feature_screen=True,
        ic_min=1.1,
    ).run(frame, ["x1", "x1_copy", "x2"])
    assert empty_result.folds[0].selected_features == []
    assert empty_result.signals["signal"].eq(0).all()


def test_lgb_requires_splitter_and_contiguous_symbol_history() -> None:
    frame = _nonlinear_data(periods=80, n_symbols=12)
    with pytest.raises(ValueError, match="splitter.*label_horizon"):
        LgbAlphaPipeline(None, params=_lgb_test_params()).run(frame, ["x1", "x2"])

    missing_time = sorted(frame["datetime"].unique())[20]
    sparse = frame.loc[
        ~(frame["datetime"].eq(missing_time) & frame["vt_symbol"].eq("S03"))
    ]
    pipeline = LgbAlphaPipeline(
        WalkForwardSplitter(train_len=20, test_len=10, min_train=10),
        params=_lgb_test_params(),
        num_boost_round=10,
    )
    with pytest.raises(ValueError, match="S03"):
        pipeline.run(sparse, ["x1", "x2"])


def test_lgb_cs_rank_transform_is_daily_and_centered() -> None:
    dates = pd.to_datetime(
        ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]
    )
    frame = pd.DataFrame(
        {
            "datetime": dates,
            "label": [10.0, 30.0, 20.0, 5.0, 10.0],
        }
    )
    pipeline = LgbAlphaPipeline(
        WalkForwardSplitter(train_len=1, test_len=1, min_train=1),
        params=_lgb_test_params(),
        label_transform="cs_rank",
    )

    labels = pipeline._training_labels(frame, "label")

    np.testing.assert_allclose(labels, [-1 / 6, 0.5, 1 / 6, 0.0, 0.5])


def test_linear_pipeline_requires_splitter_with_label_horizon_hint() -> None:
    pipeline = LinearAlphaPipeline(None)

    with pytest.raises(ValueError, match="splitter.*label_horizon"):
        pipeline.run(pd.DataFrame())


def test_pipeline_uses_filtered_alpha_dataset_raw_frame() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    rows = [
        {
            "datetime": day,
            "vt_symbol": symbol,
            "feature": float(value),
            "close": float(value + 100),
            "label": float(value),
        }
        for day_index, day in enumerate(dates)
        for symbol, value in [
            ("A", day_index),
            ("B", day_index + 10),
            ("C", day_index + 20),
        ]
    ]

    class FilteredDataset:
        pass

    dataset = FilteredDataset()
    dataset.raw_df = pl.from_pandas(
        pd.DataFrame(rows).query("vt_symbol != 'B'").drop(columns=["close"])
    )
    dataset.result_df = pl.from_pandas(pd.DataFrame(rows))

    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=2, test_len=2, min_train=2)
    )

    signals = pipeline.run(dataset, ["close", "feature"]).signals

    assert set(signals["vt_symbol"]) == {"A", "C"}

    last_columns: list[str] = []

    def record_last_column(df: pl.DataFrame) -> pl.DataFrame:
        last_columns.append(df.columns[-1])
        return df

    LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=2, test_len=2, min_train=2),
        processors=[record_last_column],
    ).run(dataset, ["close", "feature"])
    assert last_columns and set(last_columns) == {"label"}

    dataset.result_df = pl.from_pandas(pd.DataFrame(rows).drop(columns=["close"]))
    with pytest.raises(ValueError, match="close"):
        pipeline.run(dataset, ["close", "feature"])


def test_pipeline_and_factor_report_reject_interior_symbol_gaps() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    pipeline_rows = []
    complete_factor_rows = []
    sparse_close_rows = []
    for day_index, day in enumerate(dates):
        for symbol, offset in [("A", 0.0), ("B", 10.0)]:
            value = day_index + offset
            complete_factor_rows.append(
                {"datetime": day, "vt_symbol": symbol, "factor": value}
            )
            if symbol == "B" and day_index == 2:
                continue
            pipeline_rows.append(
                {
                    "datetime": day,
                    "vt_symbol": symbol,
                    "feature": value,
                    "label": value,
                }
            )
            sparse_close_rows.append(
                {"datetime": day, "vt_symbol": symbol, "close": 100 + value}
            )

    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=2, test_len=2, min_train=2)
    )
    with pytest.raises(ValueError, match="B.*1"):
        pipeline.run(pd.DataFrame(pipeline_rows), ["feature"])

    with pytest.raises(ValueError, match="B.*1"):
        factor_report(
            pd.DataFrame(complete_factor_rows),
            pd.DataFrame(sparse_close_rows),
            horizon=1,
            n_quantiles=2,
        )


def test_factor_report_allows_missing_factor_rows_with_complete_closes() -> None:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    factor_rows = []
    close_rows = []
    for day_index, day in enumerate(dates):
        for symbol, offset in [("A", 0.0), ("B", 10.0), ("C", 20.0)]:
            value = day_index + offset
            close_rows.append({"datetime": day, "vt_symbol": symbol, "close": 100 + value})
            if symbol == "B" and day_index == 2:
                continue
            factor_rows.append({"datetime": day, "vt_symbol": symbol, "factor": value})

    report = factor_report(
        pd.DataFrame(factor_rows),
        pd.DataFrame(close_rows),
        horizon=1,
        n_quantiles=2,
    )

    assert not report.daily_ic.empty


def test_symbol_histories_allow_late_listing_and_early_delisting() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    rows = []
    for day_index, day in enumerate(dates):
        rows.append(
            {
                "datetime": day,
                "vt_symbol": "A",
                "feature": float(day_index),
                "label": float(day_index),
            }
        )
        if 1 <= day_index <= 4:
            rows.append(
                {
                    "datetime": day,
                    "vt_symbol": "B",
                    "feature": float(day_index + 10),
                    "label": float(day_index + 10),
                }
            )
    frame = pd.DataFrame(rows)
    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=2, test_len=2, min_train=2)
    )

    result = pipeline.run(frame, ["feature"])
    report = factor_report(
        frame.rename(columns={"feature": "factor"})[
            ["datetime", "vt_symbol", "factor"]
        ],
        frame.assign(close=frame["label"] + 100)[
            ["datetime", "vt_symbol", "close"]
        ],
        horizon=1,
        n_quantiles=2,
    )

    assert result.folds
    assert not report.daily_ic.empty


def test_symbol_history_rows_with_nan_values_are_still_contiguous() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    rows = []
    for day_index, day in enumerate(dates):
        for symbol, offset in [("A", 0.0), ("B", 10.0)]:
            value = day_index + offset
            if symbol == "B" and day_index == 2:
                rows.append(
                    {
                        "datetime": day,
                        "vt_symbol": symbol,
                        "feature": np.nan,
                        "label": np.nan,
                    }
                )
            else:
                rows.append(
                    {
                        "datetime": day,
                        "vt_symbol": symbol,
                        "feature": value,
                        "label": value,
                    }
                )
    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=3, test_len=2, min_train=3)
    )

    result = pipeline.run(pd.DataFrame(rows), ["feature"])

    assert result.folds


def test_pipeline_rejects_duplicate_symbol_timestamp_rows() -> None:
    frame = _linear_data()
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=10, test_len=5, min_train=10)
    )

    with pytest.raises(ValueError, match="duplicate.*S00"):
        pipeline.run(duplicated, ["signal_feature"])


def test_processor_fit_only_sees_fold_training_rows() -> None:
    class TrainOnlyProcessor:
        def fit(self, frame: pd.DataFrame):
            self.last_train_time = frame["datetime"].max()
            return self

        def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
            return frame

    processor = TrainOnlyProcessor()
    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(
            train_len=20,
            test_len=5,
            label_horizon=0,
            min_train=10,
        ),
        processors=[processor],
    )
    result = pipeline.run(_linear_data(), ["signal_feature"])

    assert result.folds
    assert processor.last_train_time < result.folds[-1].fold.test_start


def test_callable_processor_uses_train_fit_window_for_combined_rows() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    train = pd.DataFrame(
        {
            "datetime": dates[:4],
            "vt_symbol": ["A"] * 4,
            "feature": [1.0, 3.0, 5.0, 7.0],
            "label": [0.0, 1.0, 2.0, 3.0],
        }
    )
    test = pd.DataFrame(
        {
            "datetime": dates[4:],
            "vt_symbol": ["A"] * 2,
            "feature": [8.0, 10.0],
            "label": [4.0, 5.0],
        }
    )
    fold = WalkForwardSplitter(
        train_len=4,
        test_len=2,
        min_train=4,
    ).split(dates)[0]
    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=4, test_len=2, min_train=4),
        processors=[process_robust_zscore_norm],
    )

    train_first, test_first = pipeline._fit_transform_processors(train, test, fold)
    changed_test = test.copy()
    changed_test.loc[0, "feature"] = 9.0
    train_changed, test_changed = pipeline._fit_transform_processors(
        train,
        changed_test,
        fold,
    )
    mad_scale = (2.0 + 1e-12) * 1.4826

    np.testing.assert_allclose(train_first["feature"], train_changed["feature"])
    assert np.isclose(test_first["feature"].iloc[0], (8.0 - 4.0) / mad_scale)
    assert np.isclose(test_changed["feature"].iloc[0], (9.0 - 4.0) / mad_scale)


def test_replace_inf_processor_keeps_train_outputs_and_model_independent_of_test() -> None:
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    rows = []
    for day_index, day in enumerate(dates):
        for symbol, value in zip(["A", "B", "C"], [1.0, 2.0, 3.0], strict=True):
            feature = value + day_index * 0.01
            rows.append(
                {
                    "datetime": day,
                    "vt_symbol": symbol,
                    "feature": feature,
                    "label": feature,
                }
            )
    frame = pd.DataFrame(rows)
    frame.loc[
        (frame["datetime"] == dates[0]) & (frame["vt_symbol"] == "A"),
        "feature",
    ] = np.inf
    changed = frame.copy()
    changed.loc[
        (changed["datetime"] == dates[4]) & (changed["vt_symbol"] == "B"),
        "feature",
    ] = np.inf
    changed.loc[
        (changed["datetime"] == dates[5]) & (changed["vt_symbol"] == "A"),
        "feature",
    ] = 1e12
    splitter = WalkForwardSplitter(train_len=4, test_len=2, min_train=4)
    pipeline = LinearAlphaPipeline(
        splitter=splitter,
        processors=[process_replace_inf],
    )
    fold = splitter.split(dates)[0]
    train = frame.loc[frame["datetime"].isin(dates[:4])].copy()
    test = frame.loc[frame["datetime"].isin(dates[4:])].copy()
    changed_test = changed.loc[changed["datetime"].isin(dates[4:])].copy()

    train_result, _ = pipeline._fit_transform_processors(train, test, fold)
    changed_train_result, _ = pipeline._fit_transform_processors(
        train,
        changed_test,
        fold,
    )
    pd.testing.assert_frame_equal(train_result, changed_train_result)

    baseline = pipeline.run(frame, ["feature"])
    modified = pipeline.run(changed, ["feature"])
    assert baseline.folds[0].selected_features == ["feature"]
    assert baseline.folds[0].selected_features == modified.folds[0].selected_features
    assert baseline.folds[0].coefficients == modified.folds[0].coefficients


def test_callable_processor_splits_filtered_rows_by_fold_timestamp() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    train = pd.DataFrame(
        {
            "datetime": dates[:2],
            "vt_symbol": ["A"] * 2,
            "feature": [1.0, np.nan],
            "label": [0.0, 1.0],
        }
    )
    test = pd.DataFrame(
        {
            "datetime": dates[2:],
            "vt_symbol": ["A"] * 2,
            "feature": [3.0, 4.0],
            "label": [2.0, 3.0],
        }
    )
    fold = WalkForwardSplitter(train_len=2, test_len=2, min_train=2).split(dates)[0]
    pipeline = LinearAlphaPipeline(
        splitter=WalkForwardSplitter(train_len=2, test_len=2, min_train=2),
        processors=[process_drop_na],
    )

    train_out, test_out = pipeline._fit_transform_processors(train, test, fold)

    assert train_out["datetime"].tolist() == [dates[0]]
    assert test_out["datetime"].tolist() == dates[2:].tolist()
