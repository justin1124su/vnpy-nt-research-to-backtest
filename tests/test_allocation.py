from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from vnpy_nt import cluster_risk_report as public_cluster_risk_report
from vnpy_nt import hrp as public_hrp
from vnpy_nt.allocation import (
    avg_corr,
    cluster_risk_report,
    correlation,
    eff_dim,
    eff_n_risk,
    eff_n_weight,
    hrp,
    inverse_vol,
    pairwise_cov,
    risk_contribution,
)


def test_hrp_allocation_helpers_are_exported() -> None:
    assert public_hrp is hrp
    assert public_cluster_risk_report is cluster_risk_report


def _lite_hrp(cov: np.ndarray) -> np.ndarray:
    # Reference parity implementation from quant-pipeline-lite/src/qpl/allocate.py::hrp.
    matrix = np.asarray(cov, dtype=float)
    matrix = (matrix + matrix.T) / 2
    n = len(matrix)
    if n == 1:
        return np.ones(1)
    vol = np.sqrt(np.maximum(np.diag(matrix), 0.0))
    denominator = np.outer(vol, vol)
    corr = np.divide(matrix, denominator, out=np.eye(n), where=denominator > 0)
    corr = np.clip((corr + corr.T) / 2, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    distance = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="average")
    order = leaves_list(tree).tolist()
    weights = np.zeros(n, dtype=float)

    def split(cluster: list[int], budget: float) -> None:
        if len(cluster) == 1:
            weights[cluster[0]] = budget
            return
        midpoint = len(cluster) // 2
        left, right = cluster[:midpoint], cluster[midpoint:]
        cov_left = matrix[np.ix_(left, left)]
        cov_right = matrix[np.ix_(right, right)]
        vol_left = np.maximum(np.sqrt(np.diag(cov_left)), 1e-12)
        vol_right = np.maximum(np.sqrt(np.diag(cov_right)), 1e-12)
        w_left = 1.0 / vol_left
        w_left /= w_left.sum()
        w_right = 1.0 / vol_right
        w_right /= w_right.sum()
        sigma_left = float(np.sqrt(max(w_left @ cov_left @ w_left, 0.0)))
        sigma_right = float(np.sqrt(max(w_right @ cov_right @ w_right, 0.0)))
        denominator = sigma_left + sigma_right
        left_share = sigma_right / denominator if denominator > 0 else 0.5
        split(left, budget * left_share)
        split(right, budget * (1.0 - left_share))

    split(order, 1.0)
    return weights / weights.sum()


def test_hrp_weights_are_nonnegative_and_normalized() -> None:
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]])

    weights = hrp(cov)

    assert np.all(weights >= 0)
    assert weights.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(hrp(np.array([[0.04]])), [1.0])


def test_hrp_two_uncorrelated_assets_uses_inverse_vol_direction() -> None:
    cov = np.diag([0.05**2, 0.10**2])

    weights = hrp(cov)

    np.testing.assert_allclose(weights, [2 / 3, 1 / 3], atol=1e-12)


def test_hrp_uses_inverse_vol_within_correlated_subcluster() -> None:
    vol_a, vol_b, vol_c = 0.10, 0.20, 0.40
    cov = np.array(
        [
            [vol_a**2, -0.5 * vol_a * vol_b, -0.5 * vol_a * vol_c],
            [-0.5 * vol_a * vol_b, vol_b**2, 0.0],
            [-0.5 * vol_a * vol_c, 0.0, vol_c**2],
        ]
    )
    corr = correlation(cov)
    distance = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    np.fill_diagonal(distance, 0.0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="average"))
    midpoint = len(order) // 2
    left, right = set(order[:midpoint]), set(order[midpoint:])
    assert {1, 2} in (left, right)
    assert {0} in (left, right)

    weights = hrp(cov)
    inner_weights = inverse_vol(cov[np.ix_([1, 2], [1, 2])])
    vol_bc = float(
        np.sqrt(inner_weights @ cov[np.ix_([1, 2], [1, 2])] @ inner_weights)
    )

    assert weights[1] / weights[2] == pytest.approx(2.0)
    assert weights[0] == pytest.approx(vol_bc / (vol_a + vol_bc))


def test_hrp_matches_quant_pipeline_lite_on_random_psd_covariances() -> None:
    rng = np.random.default_rng(20260612)

    for _ in range(20):
        n_sleeves = int(rng.integers(2, 13))
        factor = rng.normal(size=(n_sleeves, n_sleeves))
        cov = factor @ factor.T
        np.testing.assert_allclose(hrp(cov), _lite_hrp(cov), atol=1e-10)


def test_pairwise_cov_is_symmetric_and_psd_with_missing_values() -> None:
    window = np.array(
        [
            [1.0, 2.0, np.nan],
            [2.0, np.nan, 1.0],
            [3.0, 4.0, 2.0],
            [4.0, 5.0, 3.0],
            [np.nan, 6.0, 4.0],
        ]
    )

    cov = pairwise_cov(window)

    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert np.linalg.eigvalsh(cov).min() >= -1e-10
    assert np.isfinite(cov).all()


def test_pairwise_cov_repairs_non_psd_pairwise_estimate() -> None:
    window = np.array(
        [
            [-1.0, -1.0, np.nan],
            [1.0, 1.0, np.nan],
            [-1.0, np.nan, -1.0],
            [1.0, np.nan, 1.0],
            [np.nan, -1.0, 1.0],
            [np.nan, 1.0, -1.0],
        ]
    )
    raw = pd.DataFrame(window).cov(min_periods=2).fillna(0.0).to_numpy()
    assert np.linalg.eigvalsh(raw).min() < 0

    cov = pairwise_cov(window)

    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert np.linalg.eigvalsh(cov).min() >= -1e-10
    assert not np.allclose(cov, raw)


def test_allocation_diagnostics_helpers() -> None:
    cov = np.array(
        [
            [0.04, 0.01, 0.0, 0.0],
            [0.01, 0.09, 0.02, 0.0],
            [0.0, 0.02, 0.16, 0.01],
            [0.0, 0.0, 0.01, 0.25],
        ]
    )
    weights = hrp(cov)
    shares = risk_contribution(weights, cov)
    corr = correlation(cov)

    assert shares.sum() == pytest.approx(1.0)
    assert eff_n_weight(weights) == pytest.approx(1 / np.sum(weights**2))
    assert eff_n_risk(shares) == pytest.approx(1 / np.sum(shares**2))
    assert avg_corr(corr) == pytest.approx(corr[~np.eye(4, dtype=bool)].mean())
    assert np.isnan(avg_corr(np.eye(1)))
    assert eff_dim(corr) > 0


def test_cluster_risk_report_groups_and_cap_flags() -> None:
    cov = np.diag([0.04, 0.09, 0.16, 0.25])
    weights = np.array([0.4, 0.3, 0.2, 0.1])

    report = cluster_risk_report(weights, cov, depth=1, cap=0.35)

    assert report["weight"].sum() == pytest.approx(1.0)
    assert report["risk_share"].sum() == pytest.approx(1.0)
    assert len(report) <= 2
    assert report["over_cap"].tolist() == (report["risk_share"] > 0.35).tolist()
    assert report["members"].map(len).sum() == 4
