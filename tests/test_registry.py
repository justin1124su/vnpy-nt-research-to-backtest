from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pandas as pd
import pytest
from vnpy_nt.leakage import PerturbationReport
from vnpy_nt.registry import FactorCard, FactorRegistry


def _card(expression: str = "close / close.shift(1) - 1") -> FactorCard:
    return FactorCard(
        name="momentum",
        expression=expression,
        description="One-bar return",
        inputs=["close"],
        lag_bars=1,
        horizon_bars=1,
        stationarity="returns",
    )


def test_registry_round_trip_and_expression_hash(tmp_path) -> None:
    path = tmp_path / "nested" / "factors.json"
    registry = FactorRegistry(path)
    registered = registry.register(_card())

    loaded = FactorRegistry(path)
    card = loaded.get("momentum")
    assert card == registered
    assert card.expression_sha256 == hashlib.sha256(card.expression.encode()).hexdigest()
    assert card.created_at
    assert loaded.cards() == [card]
    assert loaded.to_frame().iloc[0]["perturbation_status"] == "unchecked"


def test_duplicate_registration_errors_and_expression_change_clears_result(
    tmp_path,
) -> None:
    registry = FactorRegistry(tmp_path / "factors.json")
    registry.register(_card())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(_card())

    registry.record_perturbation(
        "momentum",
        PerturbationReport(
            passed=False,
            per_cutoff=pd.DataFrame(
                {"cutoff": [pd.Timestamp("2024-01-01")], "mismatches": [1]}
            ),
        ),
    )
    assert registry.get("momentum").perturbation is not None

    updated = registry.register(
        _card("close / close.shift(2) - 1"),
        overwrite=True,
    )
    assert updated.perturbation is None
    assert registry.to_frame().iloc[0]["perturbation_status"] == "unchecked"


def test_to_frame_marks_outdated_perturbation_stale(tmp_path) -> None:
    path = tmp_path / "factors.json"
    registry = FactorRegistry(path)
    registry.register(_card())
    registry.record_perturbation(
        "momentum",
        PerturbationReport(
            passed=True,
            per_cutoff=pd.DataFrame(
                {"cutoff": [pd.Timestamp("2024-01-01")], "mismatches": [0]}
            ),
        ),
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cards"]["momentum"]["expression"] = "close.shift(1)"
    path.write_text(json.dumps(payload), encoding="utf-8")

    stale = FactorRegistry(path).to_frame().iloc[0]
    assert stale["perturbation_status"] == "stale"
    assert stale["stale"]


def test_registry_mutations_refresh_disk_state_under_lock(tmp_path) -> None:
    path = tmp_path / "factors.json"
    first = FactorRegistry(path)
    second = FactorRegistry(path)
    first.register(_card())
    second.register(
        replace(
            _card("volume.shift(1)"),
            name="volume_lag",
            inputs=["volume"],
        )
    )

    first.record_perturbation(
        "momentum",
        PerturbationReport(
            passed=True,
            per_cutoff=pd.DataFrame(
                {"cutoff": [pd.Timestamp("2024-01-01")], "mismatches": [0]}
            ),
        ),
    )

    loaded = FactorRegistry(path)
    assert {card.name for card in loaded.cards()} == {"momentum", "volume_lag"}
    assert loaded.get("momentum").perturbation["passed"] is True


def test_check_records_failed_future_shift(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range(
                "2024-01-01",
                periods=6,
                freq="D",
                tz="UTC",
            ),
            "vt_symbol": ["BTCUSDT"] * 6,
            "open": [10, 11, 12, 13, 14, 15],
            "high": [11, 12, 13, 14, 15, 16],
            "low": [9, 10, 11, 12, 13, 14],
            "close": [10, 11, 12, 13, 14, 15],
            "vwap": [10, 11, 12, 13, 14, 15],
        }
    )
    registry = FactorRegistry(tmp_path / "factors.json")
    registry.register(_card("close.shift(-1)"))

    def compute(data: pd.DataFrame) -> pd.DataFrame:
        output = data[["datetime", "vt_symbol"]].copy()
        output["future_close"] = data.groupby("vt_symbol")["close"].shift(-1)
        return output

    report = registry.check(
        "momentum",
        compute,
        frame,
        [pd.Timestamp("2024-01-04", tz="UTC")],
    )
    assert not report.passed
    assert report.per_cutoff.loc[0, "first_mismatch_ts"] == "2024-01-04T00:00:00+00:00"
    card = FactorRegistry(tmp_path / "factors.json").get("momentum")
    assert card.perturbation["passed"] is False
    assert card.perturbation["mismatches"] > 0
    assert FactorRegistry(tmp_path / "factors.json").to_frame().iloc[0][
        "perturbation_status"
    ] == "failed"


def test_check_perturbs_factor_inputs_including_volume(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range(
                "2024-01-01",
                periods=6,
                freq="D",
                tz="UTC",
            ),
            "vt_symbol": ["BTCUSDT"] * 6,
            "volume": [10, 20, 30, 40, 50, 60],
            "open": [10, 11, 12, 13, 14, 15],
        }
    )
    registry = FactorRegistry(tmp_path / "factors.json")
    registry.register(
        FactorCard(
            name="future_volume",
            expression="volume.shift(-1)",
            description="Next bar volume",
            inputs=["volume"],
            lag_bars=0,
        )
    )

    def compute(data: pd.DataFrame) -> pd.DataFrame:
        result = data[["datetime", "vt_symbol"]].copy()
        result["future_volume"] = data.groupby("vt_symbol")["volume"].shift(-1)
        return result

    cutoff = pd.Timestamp("2024-01-04", tz="UTC")
    report = registry.check("future_volume", compute, frame, [cutoff])
    assert not report.passed

    explicit_columns_report = registry.check(
        "future_volume",
        compute,
        frame,
        [cutoff],
        columns=("open",),
    )
    assert explicit_columns_report.passed


def test_check_requires_a_present_numeric_factor_input(tmp_path) -> None:
    registry = FactorRegistry(tmp_path / "factors.json")
    registry.register(
        FactorCard(
            name="missing_input",
            expression="missing.shift(1)",
            description="Unavailable input",
            inputs=["missing"],
            lag_bars=1,
        )
    )
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC"),
            "vt_symbol": ["BTCUSDT", "BTCUSDT"],
        }
    )

    with pytest.raises(ValueError, match="no numeric inputs"):
        registry.check(
            "missing_input",
            lambda data: data[["datetime", "vt_symbol"]],
            frame,
            [pd.Timestamp("2024-01-01", tz="UTC")],
        )


def test_check_detects_ratio_of_future_volume_to_future_close(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC"),
            "vt_symbol": ["BTCUSDT"] * 6,
            "volume": [10, 20, 30, 40, 50, 60],
            "close": [2, 4, 5, 8, 10, 12],
        }
    )
    registry = FactorRegistry(tmp_path / "factors.json")
    registry.register(
        FactorCard(
            name="future_ratio",
            expression="volume.shift(-1) / close.shift(-1)",
            description="Future volume divided by future close",
            inputs=["volume", "close"],
            lag_bars=0,
        )
    )

    def compute(data: pd.DataFrame) -> pd.DataFrame:
        result = data[["datetime", "vt_symbol"]].copy()
        future_volume = data.groupby("vt_symbol")["volume"].shift(-1)
        future_close = data.groupby("vt_symbol")["close"].shift(-1)
        result["future_ratio"] = future_volume / future_close
        return result

    report = registry.check(
        "future_ratio",
        compute,
        frame,
        [pd.Timestamp("2024-01-04", tz="UTC")],
    )

    assert not report.passed
    assert report.per_cutoff.loc[0, "mismatches"] == 1
    card = FactorRegistry(tmp_path / "factors.json").get("future_ratio")
    assert card.perturbation["mismatches"] == 1
    assert card.perturbation["columns"] == ["volume", "close", "volume+close"]


def test_check_detects_future_signal_only_under_joint_input_perturbation(
    tmp_path,
) -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC"),
            "vt_symbol": ["BTCUSDT"] * 6,
            "volume": [1.0] * 6,
            "close": [1.0] * 6,
        }
    )
    registry = FactorRegistry(tmp_path / "factors.json")
    registry.register(
        FactorCard(
            name="joint_threshold",
            expression="volume.shift(-1) * close.shift(-1) > 50",
            description="Joint future input threshold",
            inputs=["volume", "close"],
            lag_bars=0,
        )
    )

    def compute(data: pd.DataFrame) -> pd.DataFrame:
        result = data[["datetime", "vt_symbol"]].copy()
        future_product = (
            data.groupby("vt_symbol")["volume"].shift(-1)
            * data.groupby("vt_symbol")["close"].shift(-1)
        )
        result["joint_threshold"] = (future_product > 50).astype(float)
        return result

    report = registry.check(
        "joint_threshold",
        compute,
        frame,
        [pd.Timestamp("2024-01-04", tz="UTC")],
    )

    assert not report.passed
    assert report.per_cutoff.loc[0, "mismatches"] > 0
    assert report.per_cutoff.loc[0, "perturbed"] == "volume+close"
    card = FactorRegistry(tmp_path / "factors.json").get("joint_threshold")
    assert card.perturbation["columns"] == [
        "volume",
        "close",
        "volume+close",
    ]


def test_check_uses_earliest_mismatch_from_perturbing_second_input(
    tmp_path,
) -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=7, freq="D", tz="UTC"),
            "vt_symbol": ["BTCUSDT"] * 7,
            "volume": [10, 20, 30, 40, 50, 60, 70],
            "close": [2, 4, 6, 8, 10, 12, 14],
        }
    )
    registry = FactorRegistry(tmp_path / "factors.json")
    registry.register(
        FactorCard(
            name="two_future_inputs",
            expression="volume.shift(-1) + close.shift(-2)",
            description="Uses two future inputs",
            inputs=["volume", "close"],
            lag_bars=0,
        )
    )

    def compute(data: pd.DataFrame) -> pd.DataFrame:
        result = data[["datetime", "vt_symbol"]].copy()
        result["signal"] = (
            data.groupby("vt_symbol")["volume"].shift(-1)
            + data.groupby("vt_symbol")["close"].shift(-2)
        )
        return result

    report = registry.check(
        "two_future_inputs",
        compute,
        frame,
        [pd.Timestamp("2024-01-04", tz="UTC")],
    )
    cutoff_report = report.per_cutoff.iloc[0]

    assert cutoff_report["mismatches"] == 2
    assert cutoff_report["first_mismatch_ts"] == "2024-01-03T00:00:00+00:00"
    assert cutoff_report["first_mismatch_column"] == "signal"
    assert cutoff_report["perturbed"] == "close"


def test_check_uses_comparison_count_from_joint_report_with_added_rows(
    tmp_path,
) -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC"),
            "vt_symbol": ["BTCUSDT"] * 6,
            "volume": [1.0] * 6,
            "close": [1.0] * 6,
        }
    )
    registry = FactorRegistry(tmp_path / "factors.json")
    registry.register(
        FactorCard(
            name="joint_rows",
            expression="joint input condition",
            description="Joint perturbation adds output rows",
            inputs=["volume", "close"],
            lag_bars=0,
        )
    )

    def compute(data: pd.DataFrame) -> pd.DataFrame:
        output = pd.DataFrame(
            {
                "datetime": [pd.Timestamp("2024-01-01", tz="UTC")],
                "vt_symbol": ["BASE"],
                "signal": [0.0],
            }
        )
        if ((data["volume"] > 5) & (data["close"] > 5)).any():
            extra = pd.DataFrame(
                {
                    "datetime": pd.to_datetime(
                        ["2024-01-02", "2024-01-03"],
                        utc=True,
                    ),
                    "vt_symbol": ["EXTRA1", "EXTRA2"],
                    "signal": [1.0, 1.0],
                }
            )
            output = pd.concat([output, extra], ignore_index=True)
        return output

    report = registry.check(
        "joint_rows",
        compute,
        frame,
        [pd.Timestamp("2024-01-04", tz="UTC")],
    )
    cutoff_report = report.per_cutoff.iloc[0]

    assert cutoff_report["mismatches"] == 2
    assert cutoff_report["rows_compared"] == 3
    assert cutoff_report["mismatches"] <= cutoff_report["rows_compared"]
    assert cutoff_report["perturbed"] == "volume+close"
