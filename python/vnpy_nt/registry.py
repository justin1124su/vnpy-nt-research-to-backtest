"""Persistent factor cards with point-in-time perturbation status."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype

from vnpy_nt.leakage import PerturbationReport, perturbation_test


@dataclass
class FactorCard:
    name: str
    expression: str
    description: str
    inputs: list[str]
    lag_bars: int
    horizon_bars: int | None = None
    stationarity: str | None = None
    expression_sha256: str = ""
    created_at: str = ""
    perturbation: dict | None = None


def _expression_hash(expression: str) -> str:
    return hashlib.sha256(expression.encode("utf-8")).hexdigest()


def _json_cutoff(value: Any) -> str:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _combine_reports(
    reports: list[tuple[str, PerturbationReport]],
) -> PerturbationReport:
    """合併各種擾動；mismatches 是單次擾動的最大值。"""
    combined = reports[0][1].per_cutoff.copy()
    combined["perturbed"] = None
    for position, index in enumerate(combined.index):
        report_rows = [
            (
                report.per_cutoff.iloc[position],
                order,
                column,
            )
            for order, (column, report) in enumerate(reports)
        ]
        maximum_mismatches = max(int(row["mismatches"]) for row, _, _ in report_rows)
        max_mismatch_rows = [
            item
            for item in report_rows
            if int(item[0]["mismatches"]) == maximum_mismatches
        ]
        comparison_row, _, _ = max(
            max_mismatch_rows,
            key=lambda item: (
                int(item[0].get("rows_compared", 0)),
                -item[1],
            ),
        )
        combined.at[index, "mismatches"] = maximum_mismatches
        if "rows_compared" in combined.columns:
            combined.at[index, "rows_compared"] = comparison_row["rows_compared"]

        failures = []
        for row, order, column in report_rows:
            if row["mismatches"] > 0:
                timestamp = row.get("first_mismatch_ts")
                timestamp = pd.Timestamp(timestamp) if pd.notna(timestamp) else None
                failures.append((timestamp, order, column, row))
        if failures:
            timestamped = [failure for failure in failures if failure[0] is not None]
            first_failure = min(
                timestamped or failures,
                key=lambda failure: (
                    failure[0] is None,
                    failure[0] if failure[0] is not None else pd.Timestamp.max,
                    failure[1],
                ),
            )
            first_timestamp, _, column, row = first_failure
            combined.at[index, "first_mismatch_ts"] = (
                row["first_mismatch_ts"] if first_timestamp is not None else None
            )
            if "first_mismatch_column" in combined.columns:
                combined.at[index, "first_mismatch_column"] = row[
                    "first_mismatch_column"
                ]
            combined.at[index, "perturbed"] = column

    result = PerturbationReport(
        passed=all(report.passed for _, report in reports),
        per_cutoff=combined,
    )
    detail_frames = []
    for column, report in reports:
        details = getattr(report, "details", None)
        if details is not None:
            frame = details.copy()
            frame["column"] = column
            detail_frames.append(frame)
    if detail_frames:
        result.details = pd.concat(detail_frames, ignore_index=True)
    return result


class FactorRegistry:
    """Persist factor cards in an atomically replaced JSON document."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._cards = self._read_cards()

    def _read_cards(self) -> dict[str, FactorCard]:
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return {
                name: FactorCard(**values)
                for name, values in payload.get("cards", {}).items()
            }
        return {}

    @contextmanager
    def _exclusive_lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with lock_path.open("a+") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _save(self, cards: dict[str, FactorCard]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self.path.parent,
            prefix=f".{self.path.name}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(
                    {
                        "cards": {
                            name: asdict(card)
                            for name, card in sorted(cards.items())
                        }
                    },
                    stream,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, self.path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    def register(self, card: FactorCard, *, overwrite: bool = False) -> FactorCard:
        with self._exclusive_lock():
            current = self._read_cards()
            existing = current.get(card.name)
            if existing is not None and not overwrite:
                raise ValueError(f"factor already registered: {card.name}")

            registered = copy.deepcopy(card)
            expression_hash = _expression_hash(registered.expression)
            if existing is not None:
                if existing.expression != registered.expression:
                    registered.perturbation = None
                elif registered.perturbation is None:
                    registered.perturbation = copy.deepcopy(existing.perturbation)
                if not registered.created_at:
                    registered.created_at = existing.created_at
            registered.expression_sha256 = expression_hash
            if not registered.created_at:
                registered.created_at = datetime.now(UTC).isoformat()

            updated = copy.deepcopy(current)
            updated[registered.name] = registered
            self._save(updated)
            self._cards = updated
            return copy.deepcopy(registered)

    def get(self, name: str) -> FactorCard:
        return copy.deepcopy(self._cards[name])

    def cards(self) -> list[FactorCard]:
        return [copy.deepcopy(card) for _, card in sorted(self._cards.items())]

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for card in self.cards():
            row = asdict(card)
            current_hash = _expression_hash(card.expression)
            stale = card.expression_sha256 != current_hash
            if card.perturbation is not None:
                stale |= card.perturbation.get("expression_sha256") != current_hash
                if stale:
                    status = "stale"
                else:
                    status = (
                        "passed" if card.perturbation.get("passed") else "failed"
                    )
            else:
                status = "stale" if stale else "unchecked"
            row["status"] = status
            row["perturbation_status"] = status
            row["stale"] = bool(stale)
            rows.append(row)
        return pd.DataFrame(rows)

    def record_perturbation(
        self,
        name: str,
        report: PerturbationReport,
        *,
        columns: list[str] | None = None,
    ) -> None:
        with self._exclusive_lock():
            updated = self._read_cards()
            card = updated[name]
            expression_hash = _expression_hash(card.expression)
            record = {
                "passed": bool(report.passed),
                "checked_at": datetime.now(UTC).isoformat(),
                "cutoffs": [
                    _json_cutoff(value)
                    for value in report.per_cutoff["cutoff"].tolist()
                ],
                "mismatches": int(report.per_cutoff["mismatches"].sum()),
                "expression_sha256": expression_hash,
                "columns": list(columns or []),
            }
            card.expression_sha256 = expression_hash
            card.perturbation = record
            self._save(updated)
            self._cards = updated

    def check(
        self,
        name: str,
        compute,
        df: pd.DataFrame,
        cutoffs,
        **kwargs,
    ) -> PerturbationReport:
        cutoffs = tuple(cutoffs)
        if "columns" in kwargs:
            columns = list(kwargs["columns"])
            report = perturbation_test(compute, df, cutoffs, **kwargs)
            record_columns = columns
        else:
            card = self.get(name)
            columns = [
                column
                for column in card.inputs
                if column in df.columns and is_numeric_dtype(df[column])
            ]
            if not columns:
                raise ValueError(
                    f"factor {name} has no numeric inputs present in the dataframe"
                )
            reports = [
                (
                    column,
                    perturbation_test(
                        compute,
                        df,
                        cutoffs,
                        columns=(column,),
                        **kwargs,
                    ),
                )
                for column in columns
            ]
            if len(columns) > 1:
                combined_columns = "+".join(columns)
                reports.append(
                    (
                        combined_columns,
                        perturbation_test(
                            compute,
                            df,
                            cutoffs,
                            columns=tuple(columns),
                            **kwargs,
                        ),
                    )
                )
            report = _combine_reports(reports)
            record_columns = [column for column, _ in reports]
        self.record_perturbation(name, report, columns=record_columns)
        return report
