"""Strategy hypothesis templates and backtest gating."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_SECTIONS = (
    "## 取用的共享特徵",
    "## 對手盤",
    "### 經濟機制",
    "## 目標 Regime",
    "## 退役條件（Kill Criteria）",
)
CHECKBOX_LABELS = ("行為偏差", "制度限制", "風險偏好")


@dataclass(frozen=True)
class Hypothesis:
    path: Path
    strategy_id: str
    sha256: str


def _has_content(lines: list[str]) -> bool:
    return any(
        line.strip() and not line.strip().startswith("例：")
        for line in lines
    )


def _section_lines(lines: list[str], heading_index: int) -> list[str]:
    for index in range(heading_index + 1, len(lines)):
        if re.match(r"^#{1,6}\s", lines[index].strip()):
            return lines[heading_index + 1 : index]
    return lines[heading_index + 1 :]


def _git_errors(path: Path) -> list[str]:
    errors = []
    try:
        repo_result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=path.parent,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ["hypothesis is not inside a git repository"]
    if repo_result.returncode:
        return ["hypothesis is not inside a git repository"]

    repo_root = Path(repo_result.stdout.strip()).resolve()
    try:
        relative_path = path.relative_to(repo_root).as_posix()
    except ValueError:
        return ["hypothesis is not tracked by git"]
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", relative_path],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked.returncode:
        errors.append("hypothesis is not tracked by git")
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", relative_path],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode:
        errors.append("unable to inspect hypothesis git status")
    elif status.stdout.strip():
        errors.append("hypothesis has uncommitted changes")
    return errors


def validate_hypothesis(
    path: str | Path,
    *,
    require_commit: bool = True,
) -> Hypothesis:
    """Validate content and, by default, require a committed clean file."""
    hypothesis_path = Path(path).resolve()
    errors = []
    try:
        raw = hypothesis_path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raw = b""
        text = ""
        errors.append(f"cannot read hypothesis: {exc}")
    lines = text.splitlines()

    strategy_match = re.search(
        r"^#[ \t]*策略編號：[ \t]*(.*)$",
        text,
        re.MULTILINE,
    )
    strategy_id = strategy_match.group(1).strip() if strategy_match else ""
    if strategy_match is None:
        errors.append("missing heading: # 策略編號：")
    elif not strategy_id or strategy_id.startswith("例："):
        errors.append("missing strategy ID")

    for section in REQUIRED_SECTIONS:
        matching_indexes = [
            index for index, line in enumerate(lines) if line.strip() == section
        ]
        if not matching_indexes:
            errors.append(f"missing section: {section}")
            continue
        if not _has_content(_section_lines(lines, matching_indexes[0])):
            errors.append(f"missing content in section: {section}")

    checked_count = 0
    for label in CHECKBOX_LABELS:
        pattern = re.compile(
            rf"^\s*-\s*\[([ xX])\]\s*{re.escape(label)}\s*$",
            re.MULTILINE,
        )
        matches = list(pattern.finditer(text))
        if not matches:
            errors.append(f"missing checkbox: {label}")
        checked_count += sum(match.group(1).lower() == "x" for match in matches)
    if checked_count == 0:
        errors.append("at least one opponent checkbox must be checked")

    if require_commit:
        errors.extend(_git_errors(hypothesis_path))
    if errors:
        raise ValueError("invalid hypothesis: " + "; ".join(errors))
    return Hypothesis(
        path=hypothesis_path,
        strategy_id=strategy_id,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def set_engine_hypothesis(
    engine: Any,
    path: str | Path,
    require_commit: bool = True,
) -> None:
    engine._hypothesis_path = Path(path)
    engine._hypothesis_require_commit = require_commit


def prepare_engine_hypothesis(engine: Any) -> Hypothesis | None:
    path = getattr(engine, "_hypothesis_path", None)
    if path is None:
        engine._trial_hypothesis_hash = None
        if os.getenv("VNPY_NT_REQUIRE_HYPOTHESIS") == "1":
            raise RuntimeError("backtesting requires a strategy hypothesis")
        return None
    hypothesis = validate_hypothesis(
        path,
        require_commit=getattr(engine, "_hypothesis_require_commit", True),
    )
    engine._trial_hypothesis_hash = hypothesis.sha256
    return hypothesis
