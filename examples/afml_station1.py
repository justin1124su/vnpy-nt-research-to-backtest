"""Run the AFML data-station workflow on deterministic synthetic minute bars."""

from __future__ import annotations

import tempfile
from datetime import datetime

import pandas as pd
from vnpy.trader.constant import Interval
from vnpy_nt import (
    dollar_bars,
    perturbation_test,
    pit_universe,
    read_snapshot,
    write_snapshot,
)
from vnpy_nt.clean import clean_bars
from vnpy_nt.data import to_alpha_frame

from examples._synthetic import bars_frame, make_bars


def main() -> None:
    raw = bars_frame(
        make_bars(
            ["BTCUSDT", "ETHUSDT"],
            periods=3 * 1440,
            start=datetime(2024, 1, 1),
            interval=Interval.MINUTE,
            seed=41,
        )
    ).rename(columns={"datetime": "open_ts"})
    raw["symbol"] = raw["vt_symbol"].str.split(".").str[0]
    raw["ts"] = pd.to_datetime(raw.pop("open_ts"), utc=True) + pd.Timedelta(minutes=1)
    raw["quote_volume"] = raw["vwap"] * raw["volume"]
    raw = raw.drop(columns=["vt_symbol", "vwap"])

    cleaned, report = clean_bars(raw, interval="1m", source="synthetic-afml")
    with tempfile.TemporaryDirectory() as snapshot_root:
        snapshot_path = write_snapshot(
            cleaned,
            snapshot_root,
            "station1-cleaned",
            interval="1m",
            params={"fill": "nan"},
            report=report,
        )
        try:
            snapshot, manifest = read_snapshot(snapshot_path)
            print(f"snapshot rows={len(snapshot)} sha256={manifest.sha256}")
            universe, audit = pit_universe(
                snapshot,
                top_n=1,
                lookback=60,
                rebalance_every=60,
                exit_rank=2,
                min_history=60,
            )
            alpha_frame = to_alpha_frame(snapshot, "1m")

            def compute(frame: pd.DataFrame) -> pd.DataFrame:
                result = frame[["datetime", "vt_symbol"]].copy()
                result["mean_close_5"] = frame.groupby("vt_symbol")["close"].transform(
                    lambda values: values.rolling(5).mean()
                )
                return result

            perturbation = perturbation_test(
                compute,
                alpha_frame,
                [alpha_frame.loc[1000, "datetime"]],
            )
            bars = dollar_bars(snapshot, threshold=50_000)
            print(
                f"universe member rows={int(universe['member'].sum())} "
                f"delisted={audit.attrs['n_delisted']}"
            )
            print(
                f"perturbation passed={perturbation.passed} "
                f"rows_compared={perturbation.per_cutoff.loc[0, 'rows_compared']}"
            )
            print(f"dollar bars={len(bars)}")
        finally:
            snapshot_path.chmod(0o755)
            for path in snapshot_path.iterdir():
                path.chmod(0o644)


if __name__ == "__main__":
    main()
