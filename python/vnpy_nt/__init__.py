"""Binance USDT-M 量化研究與回測工具。"""

from vnpy_nt.allocation import cluster_risk_report, hrp
from vnpy_nt.bars import dollar_bars, volume_bars
from vnpy_nt.costs import apply_costs, cost_sensitivity, funding_cashflows, impact_costs
from vnpy_nt.data import (
    ClickHouseBarLoader,
    bars_to_alpha_frame,
    binance_usdtm_defaults,
    resample_close_stamped,
    to_alpha_lab,
)
from vnpy_nt.holdout import (
    HoldoutLock,
    assert_before_holdout,
    evaluate_holdout,
    load_lock,
    lock_holdout,
)
from vnpy_nt.hypothesis import Hypothesis, validate_hypothesis
from vnpy_nt.leakage import PerturbationReport, perturbation_test
from vnpy_nt.portfolio import RiskOverlay, compare_weight_methods, rolling_sharpe
from vnpy_nt.registry import FactorCard, FactorRegistry
from vnpy_nt.snapshot import SnapshotManifest, read_snapshot, write_snapshot
from vnpy_nt.trials import default_trials_log, log_trial, read_trials
from vnpy_nt.universe import apply_universe, pit_universe
from vnpy_nt.vision import BinanceVisionLoader

__all__ = [
    "apply_costs",
    "ClickHouseBarLoader",
    "BinanceVisionLoader",
    "cost_sensitivity",
    "cluster_risk_report",
    "compare_weight_methods",
    "funding_cashflows",
    "impact_costs",
    "hrp",
    "FactorCard",
    "FactorRegistry",
    "HoldoutLock",
    "Hypothesis",
    "PerturbationReport",
    "RiskOverlay",
    "SnapshotManifest",
    "apply_universe",
    "assert_before_holdout",
    "bars_to_alpha_frame",
    "binance_usdtm_defaults",
    "dollar_bars",
    "default_trials_log",
    "evaluate_holdout",
    "load_lock",
    "lock_holdout",
    "log_trial",
    "pit_universe",
    "perturbation_test",
    "read_snapshot",
    "read_trials",
    "resample_close_stamped",
    "rolling_sharpe",
    "to_alpha_lab",
    "volume_bars",
    "validate_hypothesis",
    "write_snapshot",
]
