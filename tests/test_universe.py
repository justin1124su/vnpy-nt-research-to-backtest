from __future__ import annotations

import pandas as pd
import pytest
from vnpy_nt.universe import apply_universe, pit_universe


def _bars(volumes: dict[str, list[float]], *, symbols_by_time=None) -> pd.DataFrame:
    times = pd.date_range(
        "2024-01-01",
        periods=len(next(iter(volumes.values()))),
        freq="D",
        tz="UTC",
    )
    rows = []
    for symbol, values in volumes.items():
        active = range(len(values)) if symbols_by_time is None else symbols_by_time.get(symbol, [])
        for index in active:
            rows.append(
                {
                    "symbol": symbol,
                    "ts": times[index],
                    "close": 100.0,
                    "quote_volume": values[index],
                    "is_gap": False,
                }
            )
    return pd.DataFrame(rows)


def test_universe_ranks_use_only_strictly_prior_volume() -> None:
    original = _bars({"AAA": [100, 10, 20], "BBB": [10, 100, 20]})
    changed = original.copy()
    changed.loc[changed["ts"].eq(pd.Timestamp("2024-01-02", tz="UTC")), "quote_volume"] *= 100

    before, _ = pit_universe(original, top_n=1, lookback=1, min_history=1)
    after, _ = pit_universe(changed, top_n=1, lookback=1, min_history=1)

    compared = before.merge(
        after,
        on=["ts", "symbol"],
        suffixes=("_before", "_after"),
    )
    through_t = compared["ts"].le(pd.Timestamp("2024-01-02", tz="UTC"))
    pd.testing.assert_series_equal(
        compared.loc[through_t, "rank_before"],
        compared.loc[through_t, "rank_after"],
        check_names=False,
    )


def test_universe_hysteresis_retains_incumbent_within_exit_rank() -> None:
    frame = _bars({"AAA": [100, 1, 1], "BBB": [10, 100, 100]})

    membership, _ = pit_universe(
        frame,
        top_n=1,
        lookback=1,
        min_history=1,
        exit_rank=2,
    )

    members = membership.loc[membership["member"]].groupby("ts")["symbol"].apply(list)
    assert members.iloc[0] == ["AAA"]
    assert members.iloc[1] == ["AAA"]


def test_member_returns_after_missing_bar_between_rebalances() -> None:
    times = pd.date_range("2024-01-01", periods=11, freq="D", tz="UTC")
    frame = _bars(
        {"AAA": [100] * 11, "BBB": [10] * 11},
        symbols_by_time={
            "AAA": [index for index in range(11) if index != 7],
            "BBB": list(range(11)),
        },
    )

    membership, audit = pit_universe(
        frame,
        top_n=1,
        lookback=1,
        rebalance_every=5,
        min_history=1,
    )
    missing_time = times[7]
    returned_time = times[8]
    returned_member = membership.loc[
        membership["ts"].eq(returned_time) & membership["symbol"].eq("AAA"),
        "member",
    ].item()

    assert audit.loc[missing_time, "n_members"] == 0
    assert audit.loc[missing_time, "n_out"] == 0
    assert returned_member
    assert audit.loc[returned_time, "n_new"] == 0


def test_delisted_symbol_can_be_selected_before_its_last_timestamp() -> None:
    frame = _bars(
        {"DELISTED": [100, 100, 0], "ACTIVE": [10, 10, 10]},
        symbols_by_time={"DELISTED": [0, 1], "ACTIVE": [0, 1, 2]},
    )

    membership, audit = pit_universe(
        frame,
        top_n=1,
        lookback=1,
        min_history=1,
    )

    delisted_rows = membership.loc[membership["symbol"].eq("DELISTED")]
    assert delisted_rows.loc[
        delisted_rows["ts"].eq(pd.Timestamp("2024-01-02", tz="UTC")),
        "member",
    ].item()
    assert not (
        membership["ts"].eq(pd.Timestamp("2024-01-03", tz="UTC"))
        & membership["symbol"].eq("DELISTED")
    ).any()
    assert audit.attrs["n_delisted"] == 1


def test_late_listing_waits_for_minimum_history() -> None:
    frame = _bars(
        {"ESTABLISHED": [100, 100, 100, 100], "LATE": [1, 1, 1, 1]},
        symbols_by_time={"ESTABLISHED": [0, 1, 2, 3], "LATE": [2, 3]},
    )

    membership, audit = pit_universe(
        frame,
        top_n=2,
        lookback=2,
    )

    late_at_first = membership.loc[
        membership["symbol"].eq("LATE") & membership["ts"].eq(pd.Timestamp("2024-01-03", tz="UTC"))
    ].iloc[0]
    assert pd.isna(late_at_first["rank"])
    assert not late_at_first["member"]
    assert audit.attrs["n_symbols_ever"] == 2


def test_min_history_cannot_exceed_lookback() -> None:
    with pytest.raises(ValueError, match="min_history must be <= lookback"):
        pit_universe(_bars({"AAA": [100.0]}), top_n=1, lookback=30, min_history=60)


def test_min_history_equal_to_lookback_is_eligible_after_full_history() -> None:
    frame = _bars({"AAA": [100.0] * 31})

    membership, _ = pit_universe(
        frame,
        top_n=1,
        lookback=30,
        min_history=30,
    )

    assert not membership.loc[0, "member"]
    assert membership.loc[30, "member"]


def test_apply_universe_keeps_only_member_rows() -> None:
    frame = _bars({"AAA": [100, 10], "BBB": [10, 100]})
    membership, _ = pit_universe(frame, top_n=1, lookback=1, min_history=1)

    selected = apply_universe(frame, membership)

    assert list(zip(selected["ts"], selected["symbol"], strict=True)) == [
        (pd.Timestamp("2024-01-02", tz="UTC"), "AAA")
    ]
