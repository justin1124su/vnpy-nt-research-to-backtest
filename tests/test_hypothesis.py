from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest
from vnpy.alpha.strategy.backtesting import BacktestingEngine as VnpyAlphaEngine
from vnpy_ctastrategy.backtesting import BacktestingEngine as VnpyCtaEngine
from vnpy_nt.alpha import BacktestingEngine as AlphaBacktestingEngine
from vnpy_nt.cta import BacktestingEngine as CtaBacktestingEngine
from vnpy_nt.hypothesis import validate_hypothesis
from vnpy_nt.trials import read_trials

VALID_HYPOTHESIS = """# 策略編號：MOM-001

## 取用的共享特徵
使用 mom_20，lag 1 bar。

## 對手盤
- [x] 行為偏差
- [ ] 制度限制
- [ ] 風險偏好

### 經濟機制
交易者對近期趨勢反應不足，造成報酬延續。

## 目標 Regime
市場流動性充足且趨勢持續。

## 退役條件（Kill Criteria）
若樣本外 RankIC 連續六個月低於零則退役。
"""


def _write_valid(path: Path) -> Path:
    path.write_text(VALID_HYPOTHESIS, encoding="utf-8")
    return path


def _stats() -> dict:
    return {
        "total_return": 1.0,
        "annual_return": 2.0,
        "sharpe_ratio": 0.5,
        "max_ddpercent": -1.0,
        "total_trade_count": 3,
    }


def test_template_fails_with_all_content_and_checkbox_errors() -> None:
    template = Path(__file__).parents[1] / "templates" / "HYPOTHESIS.md"

    with pytest.raises(ValueError) as error:
        validate_hypothesis(template, require_commit=False)

    message = str(error.value)
    assert "missing strategy ID" in message
    assert "missing content in section: ## 取用的共享特徵" in message
    assert "missing content in section: ### 經濟機制" in message
    assert "at least one opponent checkbox must be checked" in message


def test_strategy_id_cannot_be_on_a_following_line(tmp_path) -> None:
    path = tmp_path / "hypothesis.md"
    path.write_text(
        VALID_HYPOTHESIS.replace(
            "# 策略編號：MOM-001",
            "# 策略編號：\nMOM-001",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing strategy ID"):
        validate_hypothesis(path, require_commit=False)


def test_filled_hypothesis_requires_tracked_clean_commit(tmp_path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    path = _write_valid(repo / "HYPOTHESIS.md")

    with pytest.raises(ValueError, match="not tracked by git"):
        validate_hypothesis(path)
    assert validate_hypothesis(path, require_commit=False).strategy_id == "MOM-001"

    subprocess.run(["git", "-C", str(repo), "add", "HYPOTHESIS.md"], check=True)
    with pytest.raises(ValueError, match="uncommitted changes"):
        validate_hypothesis(path)

    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-q",
            "-m",
            "Commit hypothesis",
        ],
        check=True,
    )
    result = validate_hypothesis(path)
    assert result.path == path.resolve()
    assert result.strategy_id == "MOM-001"
    assert result.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_uncommitted_path_can_be_validated_without_git(tmp_path) -> None:
    path = _write_valid(tmp_path / "hypothesis.md")
    with pytest.raises(ValueError, match="not inside a git repository"):
        validate_hypothesis(path)


def test_both_engines_gate_and_log_hypothesis_hash(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("VNPY_NT_REQUIRE_HYPOTHESIS", "1")
    cta_engine = CtaBacktestingEngine()

    class Lab:
        def load_contract_setttings(self) -> dict:
            return {}

    alpha_engine = AlphaBacktestingEngine(Lab())
    with pytest.raises(RuntimeError, match="requires a strategy hypothesis"):
        cta_engine.run_backtesting()
    with pytest.raises(RuntimeError, match="requires a strategy hypothesis"):
        alpha_engine.run_backtesting()

    monkeypatch.delenv("VNPY_NT_REQUIRE_HYPOTHESIS")
    monkeypatch.setattr(VnpyCtaEngine, "run_backtesting", lambda self: None)
    monkeypatch.setattr(VnpyAlphaEngine, "run_backtesting", lambda self: None)
    monkeypatch.setattr(
        VnpyCtaEngine,
        "calculate_statistics",
        lambda self, df=None, output=True: _stats(),
    )
    monkeypatch.setattr(VnpyAlphaEngine, "calculate_statistics", lambda self: _stats())

    path = _write_valid(tmp_path / "hypothesis.md")
    expected_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    cta_engine.set_hypothesis(path, require_commit=False)
    alpha_engine.set_hypothesis(path, require_commit=False)
    trials_path = tmp_path / "trials.csv"
    monkeypatch.setenv("VNPY_NT_TRIALS_LOG", str(trials_path))

    cta_engine.run_backtesting()
    cta_engine.calculate_statistics()
    alpha_engine.run_backtesting()
    alpha_engine.calculate_statistics()

    rows = read_trials(trials_path)
    assert rows["hypothesis_hash"].tolist() == [expected_hash, expected_hash]
