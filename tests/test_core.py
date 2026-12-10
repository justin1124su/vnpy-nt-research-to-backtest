import numpy as np
import pytest
from scipy.stats import pearsonr, spearmanr
from vnpy_nt import _core


def test_fixed_point_rounding_and_cta_matching() -> None:
    assert _core.round_price(100.126, 0.01) == 100.13
    assert _core.round_quantity(1.234, 0.01) == 1.23
    assert _core.match_cta_limit("buy", 101, 99, 102, 100, 0.01) == 100
    assert _core.match_cta_limit("sell", 99, 98, 101, 100, 0.01) == 100
    assert _core.match_cta_stop("buy", 101, 99, 102, 100, 0.01) == 101
    assert _core.match_cta_stop("sell", 99, 98, 101, 100, 0.01) == 99


def test_nonpositive_increment_skips_quantization_and_unsupported_precision_errors() -> None:
    raw_price = 100.123456789
    raw_quantity = 1.123456789

    assert _core.round_price(raw_price, 0) == raw_price
    assert _core.round_quantity(raw_quantity, 0) == raw_quantity
    assert (
        _core.match_cta_limit("buy", 100, 99, 101, raw_price, 0) == 100
    )
    assert (
        _core.match_cta_limit("buy", 101, 99, 101, raw_price, 0) == raw_price
    )
    assert (
        _core.match_alpha_limit("buy", 115, 115, 120, 115, 100, 0, None) == 115
    )

    with pytest.raises(ValueError, match="precision exceeds"):
        _core.round_price(raw_price, 1e-10)
    with pytest.raises(ValueError, match="precision exceeds"):
        _core.round_quantity(raw_quantity, 1e-10)
    with pytest.raises(ValueError, match="precision exceeds"):
        _core.match_cta_limit("buy", 100, 99, 101, raw_price, 1e-12)


def test_cta_batch_matchers_preserve_fill_indices_and_prices() -> None:
    assert _core.match_cta_limit_batch(
        [True, False, True],
        [101, 99, 90],
        99,
        102,
        100,
        None,
        0.01,
    ) == [(0, 100), (1, 100)]
    assert _core.match_cta_stop_batch(
        [True, False],
        [101, 99],
        99,
        102,
        100,
        None,
        0.01,
    ) == [(0, 101), (1, 99)]
    assert _core.match_cta_limit_batch(
        [True, False],
        [101, 99],
        None,
        None,
        None,
        [100, 100],
        0.01,
    ) == [(0, 100), (1, 100)]
    assert _core.match_cta_stop_batch(
        [True, False],
        [101, 99],
        None,
        None,
        None,
        [102, 98],
        0.01,
    ) == [(0, 102), (1, 98)]


def test_rust_factor_metrics_match_scipy_with_ties_nan_and_small_groups() -> None:
    rows = _core.factor_daily_metrics(
        [0, 0, 0, 0, 1, 2],
        [1, 1, 2, 3, 9, float("nan")],
        [0.1, 0.2, -0.1, 0.3, 0.5, 0.7],
    )
    by_day = {day: (ic, rank_ic, count) for day, ic, rank_ic, count in rows}
    factors = [1, 1, 2, 3]
    returns = [0.1, 0.2, -0.1, 0.3]
    assert by_day[0][2] == 4
    assert np.isclose(by_day[0][0], pearsonr(factors, returns).statistic)
    assert np.isclose(by_day[0][1], spearmanr(factors, returns).statistic)
    assert by_day[1][2] == 1
    assert np.isnan(by_day[1][0])
    assert np.isnan(by_day[1][1])
    assert 2 not in by_day


def test_rust_quantile_assignment_orders_ties_by_symbol() -> None:
    quantiles = _core.factor_quantiles(
        [0, 0, 0, 0],
        [1, 1, 2, 3],
        ["B", "A", "C", "D"],
        [0.01, 0.02, 0.03, 0.04],
        2,
    )
    values = {(day, quantile): (ret, count) for day, quantile, ret, count in quantiles}
    assert values[(0, 1)] == (0.015, 2)
    assert values[(0, 2)] == (0.035, 2)


def test_cs_rank_standardize_matches_mean_daily_spearman_without_nan() -> None:
    day_ids = [0, 0, 0, 0, 1, 1, 1, 1]
    left = [2, 1, 3, 3, 9, 7, 8, 6]
    right = [1, 3, 2, 4, 8, 9, 6, 7]
    left_rank = _core.cs_rank_standardize(day_ids, left)
    right_rank = _core.cs_rank_standardize(day_ids, right)
    products = np.bincount(
        day_ids,
        weights=np.asarray(left_rank) * np.asarray(right_rank),
    )
    expected = _core.mean_daily_spearman(day_ids, left, right)

    assert np.isclose(products.mean(), expected, atol=1e-12)
    assert _core.cs_rank_standardize([0, 0, 0], [1, np.nan, 3])[1] == 0


def test_cs_rank_standardize_ranks_nan_at_daily_median() -> None:
    values = [1, 2, 3, 4, 5, 6, np.nan, np.nan]
    result = _core.cs_rank_standardize([0] * len(values), values)
    centered = np.asarray([-3.5, -2.5, -1.5, 1.5, 2.5, 3.5, 0, 0], dtype=float)
    expected = centered / np.linalg.norm(centered)

    np.testing.assert_allclose(result, expected, atol=1e-12)
