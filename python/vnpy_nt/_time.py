"""Timezone-safe historical time-window helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd


def _utc_timestamp(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tz is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def filter_bars_by_time(
    bars: Iterable[Any],
    start: Any = None,
    end: Any = None,
) -> list[Any]:
    start_utc = _utc_timestamp(start) if start is not None else None
    end_utc = _utc_timestamp(end) if end is not None else None
    return [
        bar
        for bar in bars
        if (start_utc is None or _utc_timestamp(bar.datetime) >= start_utc)
        and (end_utc is None or _utc_timestamp(bar.datetime) <= end_utc)
    ]


def utc_sort_key(value: Any) -> pd.Timestamp:
    return _utc_timestamp(value)
