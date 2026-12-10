"""Point-in-time liquidity universes with auditable rebalance membership."""

from __future__ import annotations

import pandas as pd


def pit_universe(
    df: pd.DataFrame,
    top_n: int,
    lookback: int,
    *,
    rebalance_every: int = 1,
    exit_rank: int | None = None,
    min_history: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank symbols using strictly prior dollar volume and retain incumbents by rank band."""
    required = {"symbol", "ts", "close", "quote_volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")
    if top_n <= 0 or lookback <= 0 or rebalance_every <= 0:
        raise ValueError("top_n, lookback, and rebalance_every must be positive")
    exit_rank = top_n if exit_rank is None else exit_rank
    min_history = lookback if min_history is None else min_history
    if exit_rank <= 0 or min_history <= 0:
        raise ValueError("exit_rank and min_history must be positive")
    if min_history > lookback:
        raise ValueError(
            f"min_history must be <= lookback (got {min_history} > {lookback})"
        )

    columns = ["ts", "symbol", "dollar_volume", "rank", "member"]
    audit_columns = ["n_eligible", "n_members", "n_new", "n_out"]
    if df.empty:
        audit = pd.DataFrame(columns=audit_columns)
        audit.attrs.update(n_symbols_ever=0, n_delisted=0)
        return pd.DataFrame(columns=columns), audit

    frame = df.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="raise")
    if frame["symbol"].isna().any():
        raise ValueError("symbol values must not be null")
    frame["symbol"] = frame["symbol"].astype(str)
    if frame.duplicated(["ts", "symbol"]).any():
        raise ValueError("input must not contain duplicate (ts, symbol) rows")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame["quote_volume"] = pd.to_numeric(frame["quote_volume"], errors="coerce")
    if "is_gap" in frame:
        is_gap = frame["is_gap"].fillna(True).astype(bool)
    else:
        is_gap = pd.Series(False, index=frame.index)
    frame["_valid_bar"] = frame["close"].notna() & ~is_gap
    frame["_dollar_volume"] = frame["quote_volume"].where(frame["_valid_bar"], 0.0)
    frame = frame.sort_values(["ts", "symbol"], kind="stable").reset_index(drop=True)
    by_symbol = frame.groupby("symbol", sort=False)
    frame["dollar_volume"] = by_symbol["_dollar_volume"].transform(
        lambda values: values.rolling(lookback, min_periods=1).sum()
    )
    frame["dollar_volume"] = frame.groupby("symbol", sort=False)["dollar_volume"].shift(1)
    frame["_history"] = by_symbol["_valid_bar"].transform(
        lambda values: values.astype("int64").rolling(lookback, min_periods=1).sum()
    )
    frame["_history"] = frame.groupby("symbol", sort=False)["_history"].shift(1)
    frame["_eligible"] = frame["_history"].ge(min_history) & frame["dollar_volume"].notna()
    frame["rank"] = frame["dollar_volume"].where(frame["_eligible"])
    frame["rank"] = frame.groupby("ts", sort=False)["rank"].rank(
        method="first",
        ascending=False,
    )

    global_last_ts = frame["ts"].max()
    last_by_symbol = frame.groupby("symbol", sort=False)["ts"].max()
    ever_symbols = int(last_by_symbol.size)
    delisted_symbols = int(last_by_symbol.lt(global_last_ts).sum())
    current_members: set[str] = set()
    membership_mask = pd.Series(False, index=frame.index)
    audit_rows: list[dict[str, object]] = []

    for time_index, (ts, row_indices) in enumerate(frame.groupby("ts", sort=True).groups.items()):
        rows = frame.loc[row_indices]
        prior_members = current_members.copy()
        eligible_rows = rows.loc[rows["_eligible"]].sort_values(
            ["dollar_volume", "symbol"],
            ascending=[False, True],
            kind="stable",
        )
        n_new = 0
        n_out = 0
        if time_index % rebalance_every == 0:
            rank_by_symbol = rows.set_index("symbol")["rank"]
            staying = {
                symbol
                for symbol in current_members
                if pd.notna(rank_by_symbol.get(symbol)) and rank_by_symbol[symbol] <= exit_rank
            }
            next_members = set(staying)
            for symbol in eligible_rows["symbol"]:
                if len(next_members) >= top_n:
                    break
                next_members.add(symbol)
            n_new = len(next_members - prior_members)
            n_out = len(prior_members - next_members)
            current_members = next_members
        member_rows = rows["symbol"].isin(current_members)
        membership_mask.loc[row_indices] = member_rows.to_numpy()
        audit_rows.append(
            {
                "ts": ts,
                "n_eligible": int(rows["_eligible"].sum()),
                "n_members": int(member_rows.sum()),
                "n_new": n_new,
                "n_out": n_out,
            }
        )

    membership = frame[["ts", "symbol", "dollar_volume", "rank"]].copy()
    membership["member"] = membership_mask.to_numpy(dtype=bool)
    audit = pd.DataFrame(audit_rows, columns=["ts", *audit_columns]).set_index("ts")
    audit.attrs.update(n_symbols_ever=ever_symbols, n_delisted=delisted_symbols)
    return membership.reset_index(drop=True), audit


def apply_universe(df: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Filter bars to rows marked as members at the matching timestamp."""
    required = {"symbol", "ts"}
    if required.difference(df.columns):
        raise ValueError("df must include symbol and ts columns")
    if required.union({"member"}).difference(membership.columns):
        raise ValueError("membership must include symbol, ts, and member columns")
    members = membership.loc[membership["member"].astype(bool), ["ts", "symbol"]]
    member_keys = pd.MultiIndex.from_arrays(
        [
            pd.DatetimeIndex(pd.to_datetime(members["ts"], utc=True)),
            members["symbol"].astype(str).to_numpy(),
        ]
    )
    frame_keys = pd.MultiIndex.from_arrays(
        [
            pd.DatetimeIndex(pd.to_datetime(df["ts"], utc=True)),
            df["symbol"].astype(str).to_numpy(),
        ]
    )
    return df.loc[frame_keys.isin(member_keys)].copy()
