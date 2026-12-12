"""長倉 covariance-based sleeve allocation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def _matrix(cov: np.ndarray) -> np.ndarray:
    matrix = np.asarray(cov, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not len(matrix):
        raise ValueError("covariance must be a non-empty square matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("covariance must be finite")
    matrix = (matrix + matrix.T) / 2
    if np.any(np.diag(matrix) < 0):
        raise ValueError("covariance diagonal must be non-negative")
    return matrix


def inverse_vol(cov: np.ndarray) -> np.ndarray:
    matrix = _matrix(cov)
    vol = np.maximum(np.sqrt(np.diag(matrix)), 1e-12)
    weights = 1.0 / vol
    return weights / weights.sum()


def risk_contribution(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    matrix = _matrix(cov)
    weight_vector = np.asarray(weights, dtype=float)
    if weight_vector.shape != (len(matrix),) or not np.isfinite(weight_vector).all():
        raise ValueError("weights must be a finite vector matching covariance")
    variance = float(weight_vector @ matrix @ weight_vector)
    if variance <= 0:
        return np.zeros_like(weight_vector)
    return weight_vector * (matrix @ weight_vector) / variance


def correlation(cov: np.ndarray) -> np.ndarray:
    matrix = _matrix(cov)
    vol = np.sqrt(np.maximum(np.diag(matrix), 0.0))
    denominator = np.outer(vol, vol)
    corr = np.divide(matrix, denominator, out=np.eye(len(matrix)), where=denominator > 0)
    corr = np.clip((corr + corr.T) / 2, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def hrp(cov: np.ndarray) -> np.ndarray:
    matrix = _matrix(cov)
    n = len(matrix)
    if n == 1:
        return np.ones(1)
    corr = correlation(matrix)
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
        weights_left = inverse_vol(cov_left)
        weights_right = inverse_vol(cov_right)
        vol_left = float(np.sqrt(max(weights_left @ cov_left @ weights_left, 0.0)))
        vol_right = float(np.sqrt(max(weights_right @ cov_right @ weights_right, 0.0)))
        denominator = vol_left + vol_right
        left_budget = vol_right / denominator if denominator > 0 else 0.5
        split(left, budget * left_budget)
        split(right, budget * (1.0 - left_budget))

    split(order, 1.0)
    return weights / weights.sum()


def eff_n_weight(weights: np.ndarray) -> float:
    weight_vector = np.asarray(weights, dtype=float)
    denominator = float(np.sum(weight_vector**2))
    return 1.0 / denominator if denominator > 0 else 0.0


def eff_n_risk(risk_shares: np.ndarray) -> float:
    shares = np.asarray(risk_shares, dtype=float)
    denominator = float(np.sum(shares**2))
    return 1.0 / denominator if denominator > 0 else 0.0


def eff_dim(corr: np.ndarray) -> float:
    eigenvalues = np.linalg.eigvalsh(_matrix(corr))
    denominator = float(np.sum(eigenvalues**2))
    total = float(np.sum(eigenvalues))
    return total**2 / denominator if denominator > 0 else 0.0


def avg_corr(corr: np.ndarray) -> float:
    matrix = _matrix(corr)
    if len(matrix) == 1:
        return float("nan")
    return float(matrix[~np.eye(len(matrix), dtype=bool)].mean())


def pairwise_cov(window: np.ndarray, psd_floor: float = 1e-10) -> np.ndarray:
    values = np.asarray(window, dtype=float)
    if values.ndim != 2:
        raise ValueError("window must be a two-dimensional array")
    if not np.isfinite(psd_floor) or psd_floor < 0:
        raise ValueError("psd_floor must be finite and >= 0")
    n_sleeves = values.shape[1]
    if n_sleeves == 0:
        return np.zeros((0, 0), dtype=float)
    covariance = pd.DataFrame(values).cov(min_periods=2).to_numpy(dtype=float)
    covariance = np.nan_to_num(
        (covariance + covariance.T) / 2,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    top = float(eigenvalues.max()) if eigenvalues.size else 0.0
    if top <= 0:
        return np.zeros((n_sleeves, n_sleeves), dtype=float)
    floor = psd_floor * top
    if float(eigenvalues.min()) < floor:
        clipped = np.clip(eigenvalues, floor, None)
        covariance = eigenvectors @ np.diag(clipped) @ eigenvectors.T
        covariance = (covariance + covariance.T) / 2
    return covariance


def cluster_risk_report(
    weights: np.ndarray,
    cov: np.ndarray,
    depth: int = 2,
    cap: float | None = None,
) -> pd.DataFrame:
    matrix = _matrix(cov)
    weight_vector = np.asarray(weights, dtype=float)
    if weight_vector.shape != (len(matrix),) or not np.isfinite(weight_vector).all():
        raise ValueError("weights must be a finite vector matching covariance")
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 0:
        raise ValueError("depth must be a non-negative integer")

    n_sleeves = len(matrix)
    corr = correlation(matrix)
    if n_sleeves == 1:
        tree = np.empty((0, 4), dtype=float)
    else:
        distance = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
        np.fill_diagonal(distance, 0.0)
        tree = linkage(squareform(distance, checks=False), method="average")
    children = {
        n_sleeves + index: (int(row[0]), int(row[1]))
        for index, row in enumerate(tree)
    }
    root = n_sleeves + len(tree) - 1 if len(tree) else 0
    groups = [root]
    for _ in range(depth):
        next_groups = []
        for node in groups:
            if node in children:
                next_groups.extend(children[node])
            else:
                next_groups.append(node)
        groups = next_groups

    def members(node: int) -> list[int]:
        if node not in children:
            return [node]
        left, right = children[node]
        return members(left) + members(right)

    shares = risk_contribution(weight_vector, matrix)
    rows = []
    for node in groups:
        group_members = members(node)
        risk_share = float(shares[group_members].sum())
        rows.append(
            {
                "cluster": node,
                "members": group_members,
                "n": len(group_members),
                "weight": float(weight_vector[group_members].sum()),
                "risk_share": risk_share,
                "over_cap": risk_share > cap if cap is not None else None,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["cluster", "members", "n", "weight", "risk_share", "over_cap"],
    ).sort_values("risk_share", ascending=False, kind="stable", ignore_index=True)
