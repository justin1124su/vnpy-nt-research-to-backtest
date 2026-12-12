"""Walk-forward 截面因子評估與線性 alpha 模型。"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from inspect import signature
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import Lasso, Ridge

from vnpy_nt import _core
from vnpy_nt.trials import (
    default_trials_log,
    input_data_hash,
    log_trial_if_configured,
)


@dataclass(frozen=True)
class WalkForwardFold:
    train_start: Any
    train_end: Any
    test_start: Any
    test_end: Any
    train_start_index: int
    train_end_index: int
    test_start_index: int
    test_end_index: int

    @property
    def train_slice(self) -> slice:
        return slice(self.train_start_index, self.train_end_index)

    @property
    def test_slice(self) -> slice:
        return slice(self.test_start_index, self.test_end_index)


class WalkForwardSplitter:
    """建立 walk-forward folds；label_horizon 是 label 最大 forward bar 數。

    例如 ts_delay(close, -3) / ts_delay(close, -1) - 1 的 horizon 為 3。
    """

    def __init__(
        self,
        train_len: int,
        test_len: int,
        step: int | None = None,
        expanding: bool = False,
        label_horizon: int = 0,
        embargo: int = 0,
        min_train: int | None = None,
    ) -> None:
        if train_len <= 0 or test_len <= 0 or label_horizon < 0 or embargo < 0:
            raise ValueError("train/test 長度需為正數，horizon/embargo 不可為負數")
        self.train_len = train_len
        self.test_len = test_len
        self.step = step or test_len
        if self.step <= 0:
            raise ValueError("step 必須為正數")
        self.expanding = expanding
        self.label_horizon = label_horizon
        self.embargo = embargo
        self.min_train = min_train if min_train is not None else train_len
        if self.min_train <= 0:
            raise ValueError("min_train 必須為正數")

    def split(self, times: Iterable[Any]) -> list[WalkForwardFold]:
        """回傳按時間排序且已套用 purge／embargo 的 folds。"""
        unique_times = sorted(set(times))
        boundary_gap = self.label_horizon + self.embargo
        folds: list[WalkForwardFold] = []
        first_train = self.min_train if self.expanding else self.train_len
        first_test = first_train + boundary_gap
        for test_start_index in range(first_test, len(unique_times), self.step):
            test_end_index = test_start_index + self.test_len
            if test_end_index > len(unique_times):
                break
            train_end_index = test_start_index - boundary_gap
            train_start_index = (
                0
                if self.expanding
                else max(0, train_end_index - self.train_len)
            )
            if train_end_index - train_start_index < self.min_train:
                continue
            folds.append(
                WalkForwardFold(
                    train_start=unique_times[train_start_index],
                    train_end=unique_times[train_end_index - 1],
                    test_start=unique_times[test_start_index],
                    test_end=unique_times[test_end_index - 1],
                    train_start_index=train_start_index,
                    train_end_index=train_end_index,
                    test_start_index=test_start_index,
                    test_end_index=test_end_index,
                )
            )
        return folds


@dataclass
class FactorReport:
    daily_ic: pd.DataFrame
    quantile_returns: pd.DataFrame
    long_short: pd.DataFrame
    top_turnover: pd.Series
    summary: dict[str, dict[str, float]]


def _callable_name(value: Any) -> dict[str, Any]:
    name = f"{type(value).__module__}.{type(value).__qualname__}"
    get_params = getattr(value, "get_params", None)
    if callable(get_params):
        try:
            return {"class": name, "params": get_params(deep=False)}
        except TypeError:
            pass
    if callable(value):
        return {
            "class": getattr(value, "__module__", type(value).__module__),
            "name": getattr(value, "__qualname__", type(value).__qualname__),
        }
    return {"class": name}


def _oos_rank_ic_mean(
    signals: pd.DataFrame,
    frame: pd.DataFrame,
    label_column: str,
) -> float:
    if signals.empty:
        return float("nan")
    unique_signals = signals.drop_duplicates(
        ["datetime", "vt_symbol"],
        keep="last",
    )
    aligned = unique_signals.merge(
        frame[["datetime", "vt_symbol", label_column]],
        on=["datetime", "vt_symbol"],
        how="inner",
        validate="many_to_one",
    ).dropna(subset=["signal", label_column])
    if aligned.empty:
        return float("nan")
    dates = sorted(aligned["datetime"].dropna().unique())
    date_ids = {pd.Timestamp(value): index for index, value in enumerate(dates)}
    day_ids = [date_ids[pd.Timestamp(value)] for value in aligned["datetime"]]
    daily = _core.factor_daily_metrics(
        day_ids,
        aligned["signal"].astype(float).tolist(),
        aligned[label_column].astype(float).tolist(),
    )
    values = [row[2] for row in daily if np.isfinite(row[2])]
    return float(np.mean(values)) if values else float("nan")


def _pandas_frame(frame: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
    if isinstance(frame, pl.DataFrame):
        return frame.to_pandas()
    return frame.copy()


def _close_long_frame(close_panel: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
    close = _pandas_frame(close_panel)
    if isinstance(close.index, pd.MultiIndex):
        close = close.reset_index()
    if {"datetime", "vt_symbol", "close"}.issubset(close.columns):
        return close[["datetime", "vt_symbol", "close"]].copy()
    if "datetime" in close.columns:
        return close.melt(id_vars="datetime", var_name="vt_symbol", value_name="close")
    close.index.name = "datetime"
    return close.reset_index().melt(
        id_vars="datetime", var_name="vt_symbol", value_name="close"
    )


def _require_contiguous_symbols(
    frame: pd.DataFrame,
    times: Sequence[Any],
    check_gaps: bool = True,
) -> None:
    duplicate_rows = frame.duplicated(["datetime", "vt_symbol"], keep=False)
    if duplicate_rows.any():
        symbols = (
            frame.loc[duplicate_rows, "vt_symbol"]
            .astype(str)
            .drop_duplicates()
            .head(10)
            .tolist()
        )
        raise ValueError(
            "duplicate (datetime, vt_symbol) rows for symbols: "
            + ", ".join(symbols)
        )

    indexed = frame.loc[
        frame["datetime"].notna(), ["datetime", "vt_symbol"]
    ]
    if not check_gaps or indexed.empty:
        return
    time_indices = pd.Index(times).get_indexer(indexed["datetime"])
    by_symbol = pd.DataFrame(
        {
            "vt_symbol": indexed["vt_symbol"].to_numpy(),
            "time_index": time_indices,
        }
    ).groupby("vt_symbol", sort=False)["time_index"].agg(["min", "max", "count"])
    missing = (by_symbol["max"] - by_symbol["min"] + 1 - by_symbol["count"])
    missing = missing[missing > 0]
    if not missing.empty:
        details = ", ".join(
            f"{symbol}: {int(count)}"
            for symbol, count in missing.head(10).items()
        )
        raise ValueError(
            "symbol histories must be contiguous between first and last dates; "
            f"missing time points: {details}. Fill missing bars (for example with "
            "rows containing NaN values) or remove the symbol."
        )


def _metric_summary(values: pd.Series) -> dict[str, float]:
    clean = values.dropna()
    mean = float(clean.mean()) if not clean.empty else float("nan")
    std = float(clean.std(ddof=1)) if len(clean) > 1 else float("nan")
    return {
        "mean": mean,
        "std": std,
        "icir": mean / std if std and np.isfinite(std) else float("nan"),
        "positive_fraction": float((clean > 0).mean()) if not clean.empty else float("nan"),
    }


def factor_report(
    df: pd.DataFrame | pl.DataFrame,
    close_panel: pd.DataFrame | pl.DataFrame,
    horizon: int = 1,
    n_quantiles: int = 5,
    *,
    trials_log: str | Path | None = None,
) -> FactorReport:
    """計算逐日 IC／RankIC、因子分層報酬與頂層換手。"""
    if horizon <= 0 or n_quantiles <= 0:
        raise ValueError("horizon 與 n_quantiles 必須為正數")
    factors = _pandas_frame(df)
    required = {"datetime", "vt_symbol", "factor"}
    if not required.issubset(factors.columns):
        raise ValueError(f"df 必須包含欄位 {sorted(required)}")
    factors = factors[["datetime", "vt_symbol", "factor"]].copy()
    factors["datetime"] = pd.to_datetime(factors["datetime"])
    factor_times = sorted(factors["datetime"].dropna().unique())
    _require_contiguous_symbols(factors, factor_times, check_gaps=False)
    closes = _close_long_frame(close_panel)
    closes["datetime"] = pd.to_datetime(closes["datetime"])
    closes = closes.sort_values(["vt_symbol", "datetime"], kind="stable")
    close_times = sorted(closes["datetime"].dropna().unique())
    _require_contiguous_symbols(closes, close_times)
    grouped_close = closes.groupby("vt_symbol", sort=False)["close"]
    closes["forward_h"] = grouped_close.shift(-horizon) / closes["close"] - 1
    closes["forward_1"] = grouped_close.shift(-1) / closes["close"] - 1
    data = factors.merge(
        closes[["datetime", "vt_symbol", "forward_h", "forward_1"]],
        on=["datetime", "vt_symbol"],
        how="left",
        validate="one_to_one",
    ).sort_values(["datetime", "factor", "vt_symbol"], kind="stable")

    dates = sorted(data["datetime"].dropna().unique())
    date_ids = {pd.Timestamp(value): index for index, value in enumerate(dates)}
    ids = [date_ids[pd.Timestamp(value)] for value in data["datetime"]]
    daily = _core.factor_daily_metrics(
        ids,
        data["factor"].astype(float).tolist(),
        data["forward_h"].astype(float).tolist(),
    )
    daily_ic = pd.DataFrame(
        [
            {
                "datetime": dates[day],
                "ic": ic,
                "rank_ic": rank_ic,
                "n": count,
            }
            for day, ic, rank_ic, count in daily
        ]
    )

    quantile_data = _core.factor_quantiles(
        ids,
        data["factor"].astype(float).tolist(),
        data["vt_symbol"].astype(str).tolist(),
        data["forward_1"].astype(float).tolist(),
        n_quantiles,
    )
    quantile_returns = pd.DataFrame(
        [
            {
                "datetime": dates[day],
                "quantile": quantile,
                "return": ret,
                "n": count,
            }
            for day, quantile, ret, count in quantile_data
        ]
    )
    if not quantile_returns.empty:
        quantile_returns["cumulative_return"] = quantile_returns.groupby(
            "quantile", sort=True
        )["return"].transform(lambda values: (1 + values).cumprod() - 1)
        quantile_returns = quantile_returns.sort_values(["datetime", "quantile"])

    if quantile_returns.empty:
        long_short = pd.DataFrame(columns=["datetime", "long_short", "cumulative_return"])
    else:
        pivot = quantile_returns.pivot(index="datetime", columns="quantile", values="return")
        bottom = pivot.get(1, pd.Series(index=pivot.index, dtype=float))
        top = pivot.get(n_quantiles, pd.Series(index=pivot.index, dtype=float))
        long_short = pd.DataFrame(
            {"datetime": pivot.index, "long_short": top - bottom}
        ).reset_index(drop=True)
        long_short["cumulative_return"] = (1 + long_short["long_short"]).cumprod() - 1

    ranked = data.loc[data["factor"].notna() & data["forward_1"].notna()].copy()
    ranked["rank"] = ranked.groupby("datetime")["factor"].rank(method="first")
    top_names: dict[pd.Timestamp, set[str]] = {}
    for dt, group in ranked.groupby("datetime", sort=True):
        count = len(group)
        cutoff = count - max(1, int(np.ceil(count / n_quantiles)))
        top_names[pd.Timestamp(dt)] = set(
            group.loc[group["rank"] > cutoff, "vt_symbol"].astype(str)
        )
    turnover: dict[pd.Timestamp, float] = {}
    previous: set[str] | None = None
    for dt, current in top_names.items():
        turnover[dt] = (
            float("nan")
            if previous is None
            else 1 - len(previous.intersection(current)) / max(len(current), 1)
        )
        previous = current
    top_turnover = pd.Series(turnover, name="top_turnover", dtype=float)
    summary = {
        "ic": _metric_summary(daily_ic.get("ic", pd.Series(dtype=float))),
        "rank_ic": _metric_summary(daily_ic.get("rank_ic", pd.Series(dtype=float))),
    }
    report = FactorReport(daily_ic, quantile_returns, long_short, top_turnover, summary)
    log_trial_if_configured(
        trials_log,
        kind="factor_report",
        params={"horizon": horizon, "n_quantiles": n_quantiles},
        metrics={
            "ic_mean": summary["ic"]["mean"],
            "icir": summary["ic"]["icir"],
            "rank_ic_mean": summary["rank_ic"]["mean"],
            "rank_icir": summary["rank_ic"]["icir"],
        },
        data_hash=input_data_hash(df, close_panel),
    )
    return report


@dataclass
class FoldSelection:
    fold: WalkForwardFold
    selected_features: list[str]
    coefficients: dict[str, float]
    rank_ic: dict[str, float]
    factor_stats: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class LinearAlphaResult:
    signals: pd.DataFrame
    folds: list[FoldSelection]


@dataclass
class LgbFoldResult:
    fold: WalkForwardFold
    selected_features: list[str]
    best_iteration: int
    feature_importance: dict[str, float]
    rank_ic: dict[str, float]
    inner_train_end: Any | None
    valid_start: Any | None


@dataclass
class LgbAlphaResult:
    signals: pd.DataFrame
    folds: list[LgbFoldResult]


class _WalkForwardPipeline:
    """共用 walk-forward 資料處理、screen 與 fold 執行流程。"""

    result_type: type[Any]

    def __init__(
        self,
        splitter: WalkForwardSplitter | None,
        corr_threshold: float,
        ic_min: float,
        processors: Sequence[Any] | None,
        feature_screen: bool,
    ) -> None:
        if not -1 <= corr_threshold <= 1 or ic_min < 0:
            raise ValueError("corr_threshold 或 ic_min 超出有效範圍")
        self.corr_threshold = corr_threshold
        self.ic_min = ic_min
        self.splitter = splitter
        self.processors = list(processors or [])
        self.feature_screen = feature_screen

    def run(
        self,
        dataset: pd.DataFrame | pl.DataFrame | Any,
        feature_columns: Sequence[str] | None = None,
        label_column: str = "label",
        *,
        trials_log: str | Path | None = None,
    ) -> Any:
        if self.splitter is None:
            raise ValueError(
                "walk-forward pipelines require an explicit splitter; set "
                "label_horizon to match the label's maximum forward bar count"
            )
        frame = self._dataset_frame(dataset)
        if not {"datetime", "vt_symbol", label_column}.issubset(frame.columns):
            raise ValueError("資料需包含 datetime、vt_symbol 與 label 欄位")
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        if feature_columns is None:
            feature_columns = self._feature_names(dataset, frame, label_column)
        features = list(feature_columns)
        missing_features = [name for name in features if name not in frame.columns]
        if missing_features:
            raw_df = getattr(dataset, "raw_df", None)
            result_df = getattr(dataset, "result_df", None)
            if raw_df is not None and result_df is not None:
                result_frame = _pandas_frame(result_df)
                result_missing = [
                    name for name in missing_features if name not in result_frame.columns
                ]
                if result_missing:
                    raise ValueError(
                        "feature columns are missing from AlphaDataset raw_df and "
                        f"result_df: {result_missing}"
                    )
                keys = ["datetime", "vt_symbol"]
                if not set(keys).issubset(result_frame.columns):
                    raise ValueError(
                        "AlphaDataset result_df must contain datetime and vt_symbol "
                        "to supplement feature columns"
                    )
                result_frame["datetime"] = pd.to_datetime(result_frame["datetime"])
                supplemental = result_frame[[*keys, *missing_features]]
                frame = frame.merge(
                    supplemental,
                    on=keys,
                    how="left",
                    sort=False,
                    validate="one_to_one",
                )
                if label_column in frame.columns:
                    frame = frame[
                        [name for name in frame.columns if name != label_column]
                        + [label_column]
                    ]
            missing_features = [name for name in features if name not in frame.columns]
            if missing_features:
                raise ValueError(
                    f"feature columns are missing from dataset: {missing_features}"
                )
        times = sorted(frame["datetime"].dropna().unique())
        _require_contiguous_symbols(frame, times)
        folds = self.splitter.split(times)
        time_index = {pd.Timestamp(value): index for index, value in enumerate(times)}
        signal_frames: list[pd.DataFrame] = []
        fold_results: list[Any] = []

        for fold in folds:
            train = frame.loc[
                frame["datetime"].map(time_index).between(
                    fold.train_start_index, fold.train_end_index - 1
                )
            ].copy()
            test = frame.loc[
                frame["datetime"].map(time_index).between(
                    fold.test_start_index, fold.test_end_index - 1
                )
            ].copy()
            train, test = self._fit_transform_processors(train, test, fold)
            train = train.replace([np.inf, -np.inf], np.nan)
            test = test.replace([np.inf, -np.inf], np.nan)
            train = train.dropna(subset=[label_column])
            fold_signals, fold_result = self._run_fold(
                train,
                test,
                features,
                label_column,
                fold,
                times,
            )
            signal_frames.append(fold_signals)
            fold_results.append(fold_result)

        signals = (
            pd.concat(signal_frames, ignore_index=True)
            if signal_frames
            else pd.DataFrame(columns=["datetime", "vt_symbol", "signal"])
        )
        result = self.result_type(signals, fold_results)
        pipeline_kinds = {
            "LinearAlphaPipeline": "linear_alpha_pipeline",
            "LgbAlphaPipeline": "lgb_alpha_pipeline",
        }
        if trials_log is not None or default_trials_log() is not None:
            log_trial_if_configured(
                trials_log,
                kind=pipeline_kinds.get(type(self).__name__, "alpha_pipeline"),
                params={
                    **self._trial_init_params,
                    "splitter": vars(self.splitter),
                    "feature_columns": features,
                    "label_column": label_column,
                },
                metrics={
                    "oos_rank_ic_mean": _oos_rank_ic_mean(
                        signals,
                        frame,
                        label_column,
                    ),
                    "fold_count": len(fold_results),
                },
                data_hash=input_data_hash(dataset),
            )
        return result

    def _run_fold(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        fold: WalkForwardFold,
        times: Sequence[Any],
    ) -> tuple[pd.DataFrame, Any]:
        selected, scores = self._select_features(train, features, label_column, fold, times)
        signals, result = self._fit_predict_fold(train, test, selected, label_column, fold, times)
        if hasattr(result, "rank_ic"):
            result.rank_ic = scores
        return signals, result

    def _fit_predict_fold(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        fold: WalkForwardFold,
        times: Sequence[Any],
    ) -> tuple[pd.DataFrame, Any]:
        raise NotImplementedError

    def _select_features(
        self,
        train: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        fold: WalkForwardFold,
        times: Sequence[Any],
    ) -> tuple[list[str], dict[str, float]]:
        if self.feature_screen:
            return self._screen_features(train, features, label_column)
        return list(features), self._feature_scores(train, features, label_column)

    def _screen_features(
        self,
        train: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        *,
        preferred: frozenset[str] = frozenset(),
    ) -> tuple[list[str], dict[str, float]]:
        train_day_ids = self._date_ids(train)
        feature_values = {
            name: train[name].to_numpy(dtype=float).tolist() for name in features
        }
        feature_scores = self._mean_rank_ic(
            train,
            features,
            label_column,
            train_day_ids,
            feature_values,
        )
        candidates = sorted(
            (name for name in features if np.isfinite(feature_scores.get(name, np.nan))),
            key=lambda name: (name in preferred, abs(feature_scores[name])),
            reverse=True,
        )
        selected: list[str] = []
        rank_vectors = {
            name: np.asarray(
                _core.cs_rank_standardize(train_day_ids, feature_values[name])
            )
            for name in candidates
        }
        for candidate in candidates:
            corr_ok = True
            for kept in selected:
                correlation = self._mean_rank_similarity(
                    train_day_ids,
                    rank_vectors[kept],
                    rank_vectors[candidate],
                )
                if np.isfinite(correlation) and abs(correlation) >= self.corr_threshold:
                    corr_ok = False
                    break
            if corr_ok:
                selected.append(candidate)
        selected = [
            name for name in selected if abs(feature_scores[name]) >= self.ic_min
        ]
        return selected, feature_scores

    def _feature_scores(
        self,
        train: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
    ) -> dict[str, float]:
        train_day_ids = self._date_ids(train)
        feature_values = {
            name: train[name].to_numpy(dtype=float).tolist() for name in features
        }
        return self._mean_rank_ic(
            train,
            features,
            label_column,
            train_day_ids,
            feature_values,
        )

    @staticmethod
    def _dataset_frame(dataset: Any) -> pd.DataFrame:
        if isinstance(dataset, (pd.DataFrame, pl.DataFrame)):
            return _pandas_frame(dataset)
        result = getattr(dataset, "raw_df", None)
        if result is None:
            result = getattr(dataset, "result_df", None)
        if result is None:
            raise ValueError("dataset 必須是 DataFrame 或已 prepare_data 的 AlphaDataset")
        return _pandas_frame(result)

    @staticmethod
    def _feature_names(dataset: Any, frame: pd.DataFrame, label_column: str) -> list[str]:
        expressions = getattr(dataset, "feature_expressions", {})
        results = getattr(dataset, "feature_results", {})
        names = list(dict.fromkeys([*expressions, *results]))
        if names:
            return [name for name in names if name in frame.columns]
        excluded = {"datetime", "vt_symbol", label_column}
        return [
            column
            for column in frame.columns
            if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
        ]

    @staticmethod
    def _date_ids(frame: pd.DataFrame) -> list[int]:
        unique_dates = sorted(frame["datetime"].dropna().unique())
        mapping = {pd.Timestamp(value): index for index, value in enumerate(unique_dates)}
        return [mapping[pd.Timestamp(value)] for value in frame["datetime"]]

    def _mean_rank_ic(
        self,
        train: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        day_ids: list[int],
        feature_values: dict[str, list[float]],
    ) -> dict[str, float]:
        label = train[label_column].to_numpy(dtype=float).tolist()
        scores: dict[str, float] = {}
        for feature in features:
            metrics = _core.factor_daily_metrics(
                day_ids,
                feature_values[feature],
                label,
            )
            values = [row[2] for row in metrics if np.isfinite(row[2])]
            scores[feature] = float(np.mean(values)) if values else float("nan")
        return scores

    @staticmethod
    def _mean_rank_similarity(
        day_ids: list[int],
        left: np.ndarray,
        right: np.ndarray,
    ) -> float:
        day_values = np.asarray(day_ids, dtype=np.int64)
        if day_values.size == 0:
            return float("nan")
        n_days = int(day_values.max()) + 1
        daily_products = np.bincount(
            day_values,
            weights=left * right,
            minlength=n_days,
        )
        left_norms = np.bincount(day_values, weights=left * left, minlength=n_days)
        right_norms = np.bincount(day_values, weights=right * right, minlength=n_days)
        valid = (left_norms > 0) & (right_norms > 0)
        return float(daily_products[valid].mean()) if valid.any() else float("nan")

    def _fit_transform_processors(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        fold: WalkForwardFold,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        for processor in self.processors:
            if hasattr(processor, "fit") and hasattr(processor, "transform"):
                processor.fit(train.copy())
                train = processor.transform(train.copy())
                test = processor.transform(test.copy())
            elif callable(processor):
                train_times = set(train["datetime"])
                test_times = set(test["datetime"])
                combined = pd.concat([train, test], ignore_index=True)
                try:
                    parameters = signature(processor).parameters
                except (TypeError, ValueError):
                    parameters = {}
                has_fit_window = any(
                    name in parameters
                    for name in ("fit_start_time", "fit_end_time")
                )
                if has_fit_window:
                    processed = self._call_processor(
                        processor,
                        combined,
                        fold.train_start,
                        fold.train_end,
                    )
                    if isinstance(processed, pl.DataFrame):
                        processed = processed.to_pandas()
                    train = processed.loc[
                        processed["datetime"].isin(train_times)
                    ].copy()
                    test = processed.loc[
                        processed["datetime"].isin(test_times)
                    ].copy()
                else:
                    processed_train = self._call_processor(
                        processor,
                        train,
                        fold.train_start,
                        fold.train_end,
                    )
                    processed_combined = self._call_processor(
                        processor,
                        combined,
                        fold.train_start,
                        fold.train_end,
                    )
                    if isinstance(processed_train, pl.DataFrame):
                        processed_train = processed_train.to_pandas()
                    if isinstance(processed_combined, pl.DataFrame):
                        processed_combined = processed_combined.to_pandas()
                    train = processed_train.loc[
                        processed_train["datetime"].isin(train_times)
                    ].copy()
                    test = processed_combined.loc[
                        processed_combined["datetime"].isin(test_times)
                    ].copy()
            if isinstance(train, pl.DataFrame):
                train = train.to_pandas()
            if isinstance(test, pl.DataFrame):
                test = test.to_pandas()
        return train, test

    @staticmethod
    def _call_processor(
        processor: Any,
        frame: pd.DataFrame,
        fit_start_time: Any,
        fit_end_time: Any,
    ) -> Any:
        try:
            parameters = signature(processor).parameters
        except (TypeError, ValueError):
            parameters = {}
        kwargs = {}
        if "fit_start_time" in parameters:
            kwargs["fit_start_time"] = fit_start_time
        if "fit_end_time" in parameters:
            kwargs["fit_end_time"] = fit_end_time
        if "df" in parameters:
            return processor(df=pl.from_pandas(frame), **kwargs)
        return processor(frame.copy(), **kwargs)


class LinearAlphaPipeline(_WalkForwardPipeline):
    """每個 walk-forward fold 獨立做 RankIC screen、去重、擬合與 OOS 預測。"""

    result_type = LinearAlphaResult

    def __init__(
        self,
        splitter: WalkForwardSplitter | None,
        model: str = "ols",
        alpha: float = 1.0,
        corr_threshold: float = 0.7,
        ic_min: float = 0.01,
        processors: Sequence[Any] | None = None,
        weight_window: int | None = None,
        min_obs: int = 20,
    ) -> None:
        if model not in {"ols", "ridge", "lasso", "equal", "rank_ic", "icir", "sharpe"}:
            raise ValueError(
                "model 必須是 ols、ridge、lasso、equal、rank_ic、icir 或 sharpe"
            )
        if alpha < 0 or not -1 <= corr_threshold <= 1 or ic_min < 0:
            raise ValueError("alpha、corr_threshold 或 ic_min 超出有效範圍")
        if not isinstance(min_obs, int) or isinstance(min_obs, bool) or min_obs < 2:
            raise ValueError("min_obs 必須是大於或等於 2 的整數")
        if weight_window is not None and (
            not isinstance(weight_window, int)
            or isinstance(weight_window, bool)
            or weight_window < min_obs
        ):
            raise ValueError("weight_window 必須是 None 或大於或等於 min_obs 的整數")
        super().__init__(
            splitter,
            corr_threshold,
            ic_min,
            processors,
            feature_screen=True,
        )
        self.model = model
        self.alpha = alpha
        self.weight_window = weight_window
        self.min_obs = min_obs
        self._trial_init_params = {
            "model": model,
            "alpha": alpha,
            "corr_threshold": corr_threshold,
            "ic_min": ic_min,
            "processors": [_callable_name(processor) for processor in self.processors],
            "weight_window": weight_window,
            "min_obs": min_obs,
        }

    def _run_fold(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        fold: WalkForwardFold,
        times: Sequence[Any],
    ) -> tuple[pd.DataFrame, FoldSelection]:
        if self.model in {"equal", "rank_ic", "icir", "sharpe"}:
            return self._fit_predict_fold(
                train, test, features, label_column, fold, times, screen=True,
            )
        return super()._run_fold(train, test, features, label_column, fold, times)

    def _fit_predict_fold(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        fold: WalkForwardFold,
        times: Sequence[Any],
        *,
        screen: bool = False,
    ) -> tuple[pd.DataFrame, FoldSelection]:
        if self.model in {"equal", "rank_ic", "icir", "sharpe"}:
            return self._fit_predict_combination_fold(
                train,
                test,
                features,
                label_column,
                fold,
                times,
                screen=screen,
            )
        model_train = train.dropna(subset=[*features, label_column]) if features else train
        coefficients: dict[str, float] = {}
        if features and len(model_train):
            x_train = model_train[list(features)].to_numpy(dtype=float)
            y_train = model_train[label_column].to_numpy(dtype=float)
            if self.model == "ols":
                matrix = np.column_stack((np.ones(len(x_train)), x_train))
                fitted = np.linalg.lstsq(matrix, y_train, rcond=None)[0]
                intercept = float(fitted[0])
                coefficients = {
                    "intercept": intercept,
                    **dict(zip(features, fitted[1:].astype(float), strict=True)),
                }
            else:
                estimator = (
                    Ridge(alpha=self.alpha)
                    if self.model == "ridge"
                    else Lasso(alpha=self.alpha, max_iter=10000)
                )
                estimator.fit(x_train, y_train)
                coefficients = {
                    "intercept": float(estimator.intercept_),
                    **dict(zip(features, estimator.coef_.astype(float), strict=True)),
                }
            valid = test.dropna(subset=list(features))
            if not valid.empty:
                signal_values = (
                    valid[list(features)].to_numpy(dtype=float)
                    @ np.asarray([coefficients[name] for name in features])
                    + coefficients["intercept"]
                )
                signals = pd.DataFrame(
                    {
                        "datetime": valid["datetime"].to_numpy(),
                        "vt_symbol": valid["vt_symbol"].to_numpy(),
                        "signal": signal_values,
                    }
                )
            else:
                signals = pd.DataFrame(columns=["datetime", "vt_symbol", "signal"])
        else:
            coefficients = {"intercept": 0.0}
            signals = pd.DataFrame(
                {
                    "datetime": test["datetime"],
                    "vt_symbol": test["vt_symbol"],
                    "signal": 0.0,
                }
            )
        return signals, FoldSelection(fold, list(features), coefficients, {})

    @staticmethod
    def _finite_mean_std(values: Sequence[float]) -> tuple[np.ndarray, float, float]:
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if not len(finite):
            return finite, float("nan"), float("nan")
        mean = float(np.mean(finite))
        std = float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan")
        if np.isfinite(std) and std <= 1e-12 * float(np.max(np.abs(finite))):
            std = 0.0
        return finite, mean, std

    @staticmethod
    def _rank_standardize_finite(
        day_ids: Sequence[int],
        values: Sequence[float],
    ) -> np.ndarray:
        day_id_array = np.asarray(day_ids, dtype=np.int64)
        value_array = np.asarray(values, dtype=float)
        standardized = np.zeros(len(value_array), dtype=float)
        finite = np.isfinite(value_array)
        if finite.any():
            standardized[finite] = _core.cs_rank_standardize(
                day_id_array[finite].tolist(),
                value_array[finite].tolist(),
            )
        return standardized

    def _fit_predict_combination_fold(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        fold: WalkForwardFold,
        times: Sequence[Any],
        *,
        screen: bool,
    ) -> tuple[pd.DataFrame, FoldSelection]:
        if self.weight_window is not None:
            start_index = max(
                fold.train_start_index,
                fold.train_end_index - self.weight_window,
            )
            window_start = pd.Timestamp(times[start_index])
            window = train.loc[train["datetime"] >= window_start]
        else:
            window = train
        day_ids = self._date_ids(window)
        day_id_array = np.asarray(day_ids, dtype=np.int64)
        label_values = window[label_column].to_numpy(dtype=float)
        raw_weights: dict[str, float] = {}
        factor_stats: dict[str, dict[str, float]] = {}

        for feature in features:
            values = window[feature].to_numpy(dtype=float)
            value_list = values.tolist()
            daily_metrics = _core.factor_daily_metrics(
                day_ids,
                value_list,
                label_values.tolist(),
            )
            rank_ic_values, rank_ic_mean, rank_ic_std = self._finite_mean_std(
                [row[2] for row in daily_metrics]
            )

            z_values = self._rank_standardize_finite(
                day_ids,
                values,
            )
            n_days = int(day_id_array.max()) + 1 if day_id_array.size else 0
            daily_returns: list[float] = []
            if n_days:
                with np.errstate(over="ignore", invalid="ignore"):
                    products = z_values * label_values
                finite_products = np.isfinite(products)
                numerators = np.bincount(
                    day_id_array,
                    weights=np.where(finite_products, products, 0.0),
                    minlength=n_days,
                )
                denominators = np.bincount(
                    day_id_array,
                    weights=np.abs(z_values),
                    minlength=n_days,
                )
                present_days = np.bincount(day_id_array, minlength=n_days) > 0
                invalid_products = (
                    np.bincount(
                        day_id_array,
                        weights=(~finite_products).astype(float),
                        minlength=n_days,
                    )
                    > 0
                )
                valid_days = (
                    present_days
                    & (denominators > 0)
                    & np.isfinite(numerators)
                    & np.isfinite(denominators)
                    & ~invalid_products
                )
                day_returns = numerators[valid_days] / denominators[valid_days]
                daily_returns = day_returns[np.isfinite(day_returns)].tolist()
            return_values, return_mean, return_std = self._finite_mean_std(daily_returns)

            icir = (
                rank_ic_mean / rank_ic_std
                if np.isfinite(rank_ic_mean) and np.isfinite(rank_ic_std) and rank_ic_std > 0
                else float("nan")
            )
            sharpe = (
                return_mean / return_std
                if np.isfinite(return_mean) and np.isfinite(return_std) and return_std > 0
                else float("nan")
            )
            factor_stats[feature] = {
                "rank_ic_mean": rank_ic_mean,
                "rank_ic_std": rank_ic_std,
                "icir": float(icir),
                "ret_mean": return_mean,
                "ret_std": return_std,
                "sharpe": float(sharpe),
                "n_days": float(len(rank_ic_values)),
            }

            if self.model in {"equal", "rank_ic"}:
                if len(rank_ic_values) < self.min_obs or not np.isfinite(rank_ic_mean):
                    raw_weight = 0.0
                elif self.model == "equal":
                    raw_weight = float(np.sign(rank_ic_mean))
                else:
                    raw_weight = rank_ic_mean
            elif self.model == "icir":
                raw_weight = icir if np.isfinite(icir) else 0.0
                if len(rank_ic_values) < self.min_obs:
                    raw_weight = 0.0
            else:
                raw_weight = sharpe if np.isfinite(sharpe) else 0.0
                if len(return_values) < self.min_obs:
                    raw_weight = 0.0
            raw_weights[feature] = float(raw_weight)

        feature_scores: dict[str, float] = {}
        if screen:
            preferred = frozenset(name for name, weight in raw_weights.items() if weight != 0.0)
            features, feature_scores = self._screen_features(
                train.dropna(subset=list(features), how="all"),
                features,
                label_column,
                preferred=preferred,
            )
            raw_weights = {name: raw_weights[name] for name in features}
            factor_stats = {name: factor_stats[name] for name in features}

        absolute_total = float(sum(abs(weight) for weight in raw_weights.values()))
        if absolute_total > 0 and np.isfinite(absolute_total):
            weights = {feature: weight / absolute_total for feature, weight in raw_weights.items()}
        else:
            weights = dict.fromkeys(raw_weights, 0.0)

        if features and any(weight != 0 for weight in weights.values()) and not test.empty:
            test_day_ids = self._date_ids(test)
            signal_values = np.zeros(len(test), dtype=float)
            for feature, weight in weights.items():
                if weight == 0:
                    continue
                standardized = self._rank_standardize_finite(
                    test_day_ids,
                    test[feature].to_numpy(dtype=float),
                )
                signal_values += weight * standardized
        else:
            signal_values = np.zeros(len(test), dtype=float)

        signals = pd.DataFrame(
            {
                "datetime": test["datetime"].to_numpy(),
                "vt_symbol": test["vt_symbol"].to_numpy(),
                "signal": signal_values,
            }
        )
        coefficients = {"intercept": 0.0, **weights}
        return signals, FoldSelection(
            fold,
            list(features),
            coefficients,
            feature_scores,
            factor_stats,
        )


class LgbAlphaPipeline(_WalkForwardPipeline):
    """以 LightGBM 執行含 purged 內部驗證的 walk-forward 預測。"""

    result_type = LgbAlphaResult

    def __init__(
        self,
        splitter: WalkForwardSplitter | None,
        params: dict[str, Any] | None = None,
        num_boost_round: int = 1000,
        early_stopping_rounds: int = 50,
        valid_len: int = 0,
        feature_screen: bool = False,
        corr_threshold: float = 0.7,
        ic_min: float = 0.01,
        label_transform: str = "raw",
        processors: Sequence[Any] | None = None,
    ) -> None:
        if num_boost_round <= 0 or early_stopping_rounds <= 0 or valid_len < 0:
            raise ValueError(
                "num_boost_round 與 early_stopping_rounds 必須為正數，"
                "valid_len 不可為負數"
            )
        if label_transform not in {"raw", "cs_rank"}:
            raise ValueError("label_transform 必須是 raw 或 cs_rank")
        super().__init__(
            splitter,
            corr_threshold,
            ic_min,
            processors,
            feature_screen=feature_screen,
        )
        self.params = {
            "objective": "regression",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "seed": 0,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
        if params:
            self.params.update(params)
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.valid_len = valid_len
        self.label_transform = label_transform
        self._trial_init_params = {
            "params": self.params.copy(),
            "num_boost_round": num_boost_round,
            "early_stopping_rounds": early_stopping_rounds,
            "valid_len": valid_len,
            "feature_screen": feature_screen,
            "corr_threshold": corr_threshold,
            "ic_min": ic_min,
            "label_transform": label_transform,
            "processors": [_callable_name(processor) for processor in self.processors],
        }

    def _fit_predict_fold(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        fold: WalkForwardFold,
        times: Sequence[Any],
    ) -> tuple[pd.DataFrame, LgbFoldResult]:
        model_train, valid, inner_train_end, valid_start = (
            self._split_inner_validation(train, fold, times)
        )

        if not features or model_train.empty:
            signals = pd.DataFrame(
                {
                    "datetime": test["datetime"].to_numpy(),
                    "vt_symbol": test["vt_symbol"].to_numpy(),
                    "signal": np.zeros(len(test), dtype=float),
                }
            )
            return signals, LgbFoldResult(
                fold,
                list(features),
                0,
                {},
                {},
                inner_train_end,
                valid_start,
            )

        train_set = lgb.Dataset(
            model_train[list(features)],
            label=self._training_labels(model_train, label_column),
            feature_name=list(features),
        )
        if valid is not None:
            valid_set = lgb.Dataset(
                valid[list(features)],
                label=self._training_labels(valid, label_column),
                reference=train_set,
                feature_name=list(features),
            )
            booster = lgb.train(
                self.params,
                train_set,
                num_boost_round=self.num_boost_round,
                valid_sets=[valid_set],
                callbacks=[
                    lgb.early_stopping(
                        self.early_stopping_rounds,
                        verbose=False,
                    )
                ],
            )
        else:
            booster = lgb.train(
                self.params,
                train_set,
                num_boost_round=self.num_boost_round,
            )

        best_iteration = int(booster.best_iteration or booster.current_iteration())
        importance = {
            name: float(value)
            for name, value in zip(
                features,
                booster.feature_importance(importance_type="gain"),
                strict=True,
            )
        }
        if test.empty:
            signals = pd.DataFrame(columns=["datetime", "vt_symbol", "signal"])
        else:
            predictions = booster.predict(
                test[list(features)],
                num_iteration=best_iteration,
            )
            signals = pd.DataFrame(
                {
                    "datetime": test["datetime"].to_numpy(),
                    "vt_symbol": test["vt_symbol"].to_numpy(),
                    "signal": predictions,
                }
            )
        return signals, LgbFoldResult(
            fold,
            list(features),
            best_iteration,
            importance,
            {},
            inner_train_end,
            valid_start,
        )

    def _select_features(
        self,
        train: pd.DataFrame,
        features: Sequence[str],
        label_column: str,
        fold: WalkForwardFold,
        times: Sequence[Any],
    ) -> tuple[list[str], dict[str, float]]:
        inner_train, _, _, _ = self._split_inner_validation(train, fold, times)
        if self.feature_screen:
            return self._screen_features(inner_train, features, label_column)
        return list(features), self._feature_scores(
            inner_train,
            features,
            label_column,
        )

    def _split_inner_validation(
        self,
        train: pd.DataFrame,
        fold: WalkForwardFold,
        times: Sequence[Any],
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, Any | None, Any | None]:
        if not self.valid_len:
            return train, None, None, None

        purge_gap = self.splitter.label_horizon + self.splitter.embargo
        valid_start_index = fold.train_end_index - self.valid_len
        inner_train_end_index = valid_start_index - purge_gap
        inner_train_count = inner_train_end_index - fold.train_start_index
        if inner_train_count < 1:
            raise ValueError(
                "valid_len and purge must leave at least one inner training time point"
            )
        inner_times = times[fold.train_start_index:inner_train_end_index]
        valid_times = times[valid_start_index:fold.train_end_index]
        inner_train = train.loc[train["datetime"].isin(inner_times)].copy()
        valid = train.loc[train["datetime"].isin(valid_times)].copy()
        return (
            inner_train,
            valid,
            times[inner_train_end_index - 1],
            times[valid_start_index],
        )

    def _training_labels(self, frame: pd.DataFrame, label_column: str) -> np.ndarray:
        if self.label_transform == "raw":
            return frame[label_column].to_numpy(dtype=float)
        ranks = frame.groupby("datetime", sort=False)[label_column].rank(
            method="average",
            pct=True,
        )
        return ranks.to_numpy(dtype=float) - 0.5
