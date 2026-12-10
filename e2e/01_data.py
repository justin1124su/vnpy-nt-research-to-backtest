"""Stage 1: Binance Vision 1m klines + funding -> clean -> 1d / 1h per-symbol parquet."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
from vnpy_nt import BinanceVisionLoader
from vnpy_nt.clean import clean_bars
from vnpy_nt.data import resample_close_stamped

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("E2E_CACHE", Path.home() / "data" / "vision"))
OUT = ROOT / "data"
START = pd.Timestamp("2023-01-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")
LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"


def _list_months(symbol: str, kind: str) -> list[str]:
    folder = "1m/" if kind == "klines" else ""
    prefix = f"data/futures/um/monthly/{kind}/{symbol}/{folder}"
    months, marker = [], ""
    while True:
        query = {"prefix": prefix}
        if marker:
            query["marker"] = marker
        url = f"{LIST_URL}?{urllib.parse.urlencode(query)}"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    root = ElementTree.fromstring(response.read())
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        keys = [
            element.text or ""
            for element in root.iter()
            if element.tag.rsplit("}", 1)[-1] == "Key"
        ]
        for key in keys:
            if key.endswith(".zip"):
                months.append(key[-11:-4])
        truncated = any(
            (element.text or "").lower() == "true"
            for element in root.iter()
            if element.tag.rsplit("}", 1)[-1] == "IsTruncated"
        )
        if not truncated or not keys:
            return sorted(set(months))
        marker = keys[-1]


def process(symbol: str) -> dict:
    months = [m for m in _list_months(symbol, "klines") if "2023-01" <= m <= "2026-11"]
    if not months:
        return {"symbol": symbol, "status": "no_data"}
    first = max(START, pd.Timestamp(months[0] + "-01", tz="UTC"))
    last = min(END, pd.Timestamp(months[-1] + "-01", tz="UTC") + pd.offsets.MonthBegin(1))
    loader = BinanceVisionLoader(CACHE, workers=4)
    raw = loader.load_bars([symbol], first + pd.Timedelta(minutes=1), last)
    if raw.empty:
        return {"symbol": symbol, "status": "empty"}
    clean, report = clean_bars(raw, interval="1m", source="binance_vision")
    daily, n_daily = resample_close_stamped(clean, "1d", incomplete="gap", min_coverage=0.95)
    hourly, n_hourly = resample_close_stamped(clean, "1h", incomplete="gap")
    (OUT / "1d").mkdir(parents=True, exist_ok=True)
    (OUT / "1h").mkdir(parents=True, exist_ok=True)
    (OUT / "funding").mkdir(parents=True, exist_ok=True)
    daily.to_parquet(OUT / "1d" / f"{symbol}.parquet", index=False)
    hourly.to_parquet(OUT / "1h" / f"{symbol}.parquet", index=False)
    funding = loader.load_funding([symbol], first, last - pd.Timedelta(milliseconds=1))
    funding.to_parquet(OUT / "funding" / f"{symbol}.parquet", index=False)
    per_symbol = report.per_symbol
    stats = (
        per_symbol.reset_index().iloc[0].to_dict()
        if isinstance(per_symbol, pd.DataFrame) and not per_symbol.empty
        else {}
    )
    return {
        "symbol": symbol,
        "status": "ok",
        "first_month": months[0],
        "last_month": months[-1],
        "rows_1m": int(len(clean)),
        "rows_1d": int(len(daily)),
        "incomplete_1d": int(n_daily),
        "incomplete_1h": int(n_hourly),
        "funding_rows": int(len(funding)),
        "clean": {key: str(value) for key, value in stats.items()},
    }


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    OUT.mkdir(parents=True, exist_ok=True)
    override = os.environ.get("E2E_SYMBOLS")
    symbols = override.split(",") if override else BinanceVisionLoader(CACHE).list_symbols()
    done_path = OUT / "status.jsonl"
    done = set()
    if done_path.exists():
        for line in done_path.read_text().splitlines():
            row = json.loads(line)
            if row["status"] != "error":
                done.add(row["symbol"])
    todo = [symbol for symbol in symbols if symbol not in done]
    print(f"symbols={len(symbols)} todo={len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool, done_path.open("a") as out:
        futures = {pool.submit(process, symbol): symbol for symbol in todo}
        for index, future in enumerate(as_completed(futures), 1):
            symbol = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "symbol": symbol,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc()[-2000:],
                }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{index}/{len(todo)}] {symbol} {row['status']}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
