"""Download and clean one month of Binance Vision USDT-M minute bars."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from vnpy_nt import BinanceVisionLoader
from vnpy_nt.clean import clean_bars


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    parser.add_argument("--month", default="2024-01", help="UTC month in YYYY-MM form")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "vnpy-nt" / "vision",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    month = pd.Period(args.month, freq="M")
    start = month.start_time.tz_localize("UTC") + pd.Timedelta(minutes=1)
    end = (month + 1).start_time.tz_localize("UTC")
    loader = BinanceVisionLoader(args.cache_dir, workers=args.workers)
    downloaded = loader.load_bars(args.symbols, start, end)
    cleaned, report = clean_bars(downloaded, interval="1m", source="binance_vision")
    print(f"downloaded rows={len(downloaded)}; cleaned rows={len(cleaned)}")
    print(report.per_symbol.to_string())


if __name__ == "__main__":
    main()
