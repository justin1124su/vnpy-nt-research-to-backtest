"""以合成髒資料示範 K 線清洗與缺口保留流程。"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from vnpy.trader.constant import Interval
from vnpy_nt.clean import clean_bars
from vnpy_nt.data import resample_close_stamped, to_alpha_frame
from vnpy_nt.research import _require_contiguous_symbols

from examples._synthetic import bars_frame, make_bars


def _close_stamped(symbol: str, start: datetime, periods: int, seed: int) -> pd.DataFrame:
    frame = bars_frame(
        make_bars(
            [symbol],
            periods,
            start=start,
            interval=Interval.MINUTE,
            seed=seed,
        )
    ).rename(columns={"datetime": "open_ts", "vt_symbol": "symbol"})
    frame["symbol"] = frame["symbol"].str.split(".").str[0].str.lower()
    frame["ts"] = pd.to_datetime(frame.pop("open_ts")) + pd.Timedelta(minutes=1)
    frame["quote_volume"] = frame["vwap"] * frame["volume"]
    return frame.drop(columns="vwap")


def main() -> None:
    raw = pd.concat(
        [
            _close_stamped("btcusdt", datetime(2024, 1, 1), 180, seed=17),
            _close_stamped("ethusdt", datetime(2024, 1, 1, 0, 30), 150, seed=29),
        ],
        ignore_index=True,
    )
    missing_minutes = pd.date_range("2024-01-01 00:41", periods=5, freq="min")
    raw = raw.loc[
        ~(raw["symbol"].eq("btcusdt") & raw["ts"].isin(missing_minutes))
    ].copy()
    duplicate = raw.loc[
        raw["symbol"].eq("btcusdt")
        & raw["ts"].eq(pd.Timestamp("2024-01-01 00:20"))
    ].copy()
    duplicate["symbol"] = "BTCUSDT"
    raw = pd.concat([raw, duplicate], ignore_index=True)

    invalid_row = raw.index[
        raw["symbol"].eq("btcusdt")
        & raw["ts"].eq(pd.Timestamp("2024-01-01 01:20"))
    ][0]
    raw.loc[invalid_row, "high"] = raw.loc[invalid_row, "low"] - 1

    spike = raw["symbol"].eq("btcusdt") & raw["ts"].eq(
        pd.Timestamp("2024-01-01 02:01")
    )
    raw.loc[spike, "close"] *= 10
    raw.loc[spike, "high"] = raw.loc[spike, "close"] * 1.01
    raw.loc[spike, "low"] = raw.loc[spike, ["open", "close"]].min(axis=1) * 0.99
    raw.loc[spike, "quote_volume"] = raw.loc[spike, "close"] * raw.loc[spike, "volume"]

    cleaned, report = clean_bars(
        raw,
        interval="1m",
        fill="nan",
        on_invalid="mask",
        outlier_mad=5,
        outlier_window=30,
        source="synthetic",
    )
    assert report.per_symbol.loc["BTCUSDT", "outliers"] >= 1
    print(
        f"source={report.source} rows={report.rows_in}->{report.rows_out} "
        f"quote_volume_estimated={report.quote_volume_estimated}"
    )
    print(report.per_symbol.to_string())

    hourly, dropped = resample_close_stamped(
        cleaned,
        "1h",
        incomplete="gap",
    )
    alpha_frame = to_alpha_frame(hourly, "1h")
    times = sorted(alpha_frame["datetime"].unique())
    _require_contiguous_symbols(alpha_frame, times)
    print(f"hourly rows={len(hourly)} incomplete buckets={dropped}")
    print(f"Alpha rows={len(alpha_frame)} gap rows={alpha_frame['close'].isna().sum()}")


if __name__ == "__main__":
    main()
