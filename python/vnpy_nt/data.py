"""ClickHouse 與 close-stamped K 線資料工具。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from clickhouse_connect import get_client
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData

if TYPE_CHECKING:
    from clickhouse_connect.driver.client import Client
    from vnpy.alpha.lab import AlphaLab

BAR_QUERY = """
SELECT symbol, ts, open, high, low, close, volume, quote_volume
FROM crypto.bars_1m
WHERE symbol IN {symbols:Array(String)}
  AND ts > {t0:DateTime64(3, 'UTC')} AND ts <= {t1:DateTime64(3, 'UTC')}
ORDER BY symbol, ts
"""

INTERVALS: dict[str, tuple[str, int, Interval]] = {
    "1m": ("1min", 1, Interval.MINUTE),
    "1h": ("1h", 60, Interval.HOUR),
    "1d": ("1d", 1440, Interval.DAILY),
}


class ClickHouseBarLoader:
    """從 ClickHouse 載入 Binance USDT-M 1 分鐘 K 線。"""

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str = "crypto",
        client: Client | None = None,
        secure: bool = False,
        **client_kwargs: Any,
    ) -> None:
        self.client = client or get_client(
            host=host,
            port=port,
            username=user,
            password=password,
            database=database,
            secure=secure,
            **client_kwargs,
        )

    def load(
        self,
        symbols: list[str],
        t0: pd.Timestamp,
        t1: pd.Timestamp,
        batch_size: int | None = None,
    ) -> pd.DataFrame:
        """依指定時間範圍回傳排序後的 1 分鐘 OHLCV。"""
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size 必須為正數")
        symbols = list(dict.fromkeys(symbols))
        if not symbols:
            return pd.DataFrame(
                columns=[
                    "symbol",
                    "ts",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_volume",
                ]
            )
        step = batch_size or len(symbols)
        frames = [
            self.client.query_df(
                BAR_QUERY,
                parameters={"symbols": symbols[start : start + step], "t0": t0, "t1": t1},
            )
            for start in range(0, len(symbols), step)
        ]
        result = pd.concat(frames, ignore_index=True)
        return result.sort_values(["symbol", "ts"], kind="stable").reset_index(drop=True)


def resample_close_stamped(
    df_1m: pd.DataFrame,
    interval: str,
    require_full: bool = True,
    incomplete: Literal["drop", "gap"] = "drop",
    min_coverage: float = 1.0,
) -> tuple[pd.DataFrame, int]:
    """重採樣 close-stamped K 線並回傳低於覆蓋門檻的 bucket 數。

    Partial bucket may have ``is_gap=True`` while retaining valid prices; use
    ``coverage`` to distinguish it from a gap bucket with masked prices. Keep
    ``min_coverage=1.0`` for intervals below 1d; 0.95 is a suggested, not
    mandatory, threshold for daily research.
    """
    if interval not in INTERVALS:
        raise ValueError(f"不支援的 interval：{interval}")
    if incomplete not in {"drop", "gap"}:
        raise ValueError("incomplete 必須是 'drop' 或 'gap'")
    if incomplete == "gap" and not require_full:
        raise ValueError("incomplete='gap' requires require_full=True")
    try:
        valid_coverage = bool(np.isfinite(min_coverage) and 0 < min_coverage <= 1)
    except (TypeError, ValueError):
        valid_coverage = False
    if not valid_coverage:
        raise ValueError("min_coverage must be in (0, 1]")
    if df_1m.empty:
        result = df_1m.copy()
        result["coverage"] = pd.Series(dtype="float64", index=result.index)
        return result, 0

    freq, expected_count, _ = INTERVALS[interval]
    frame = df_1m.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    frame = frame.sort_values(["symbol", "ts"], kind="stable")
    has_gap = "is_gap" in frame.columns
    has_outlier = "is_outlier" in frame.columns
    if has_gap:
        frame["is_gap"] = frame["is_gap"].fillna(True).astype(bool)
        frame["_valid_minute"] = ~frame["is_gap"]
        frame.loc[frame["is_gap"], ["open", "high", "low", "close"]] = np.nan
    else:
        frame["_valid_minute"] = frame["close"].notna()
    frame.loc[~frame["_valid_minute"], ["open", "high", "low", "close"]] = np.nan
    if has_outlier:
        frame["is_outlier"] = frame["is_outlier"].fillna(False).astype(bool)
    frame["bucket_close"] = frame["ts"].dt.ceil(freq)

    grouped = frame.groupby(["symbol", "bucket_close"], sort=True, observed=True)
    aggregations: dict[str, tuple[str, str]] = {
        "open": ("open", "first"),
        "high": ("high", "max"),
        "low": ("low", "min"),
        "close": ("close", "last"),
        "volume": ("volume", "sum"),
        "quote_volume": ("quote_volume", "sum"),
        "valid_count": ("_valid_minute", "sum"),
        "_rows": ("ts", "size"),
        "_unique_ts": ("ts", "nunique"),
    }
    if has_gap:
        aggregations["is_gap"] = ("is_gap", "max")
    if has_outlier:
        aggregations["is_outlier"] = ("is_outlier", "max")
    result = grouped.agg(**aggregations)
    required = int(np.ceil(min_coverage * expected_count - 1e-9))
    complete = (result["valid_count"] >= required) & (
        result["_rows"] == result["_unique_ts"]
    )
    result["coverage"] = result["valid_count"].astype("float64") / expected_count
    if require_full:
        dropped = int((~complete).sum())
        if incomplete == "drop":
            result = result.loc[complete]
    else:
        dropped = 0
    if incomplete == "gap":
        if "is_gap" not in result.columns:
            result["is_gap"] = False
        result["is_gap"] = result["is_gap"].fillna(False).astype(bool)
        incomplete_buckets = ~complete.loc[result.index]
        result.loc[incomplete_buckets, ["open", "high", "low", "close"]] = np.nan
        result.loc[incomplete_buckets, ["volume", "quote_volume"]] = 0.0
        result.loc[incomplete_buckets, "is_gap"] = True
    elif has_gap:
        result["is_gap"] = result["is_gap"].fillna(False).astype(bool)
    result = result.drop(columns=["valid_count", "_rows", "_unique_ts"]).reset_index().rename(
        columns={"bucket_close": "ts"}
    )
    return result, dropped


def to_bar_data(df: pd.DataFrame, interval: str) -> list[BarData]:
    """將重採樣 K 線轉成 vn.py 的 open-stamped BarData。"""
    if interval not in INTERVALS:
        raise ValueError(f"不支援的 interval：{interval}")
    _, _, vnpy_interval = INTERVALS[interval]
    duration = pd.Timedelta(minutes=INTERVALS[interval][1])
    exchange = getattr(Exchange, "BINANCE", Exchange.GLOBAL)
    bars: list[BarData] = []
    for row in df.itertuples(index=False):
        if pd.isna(row.close):
            continue
        bucket_close = pd.Timestamp(row.ts)
        if bucket_close.tzinfo is None:
            bucket_close = bucket_close.tz_localize("UTC")
        else:
            bucket_close = bucket_close.tz_convert("UTC")
        bars.append(
            BarData(
                symbol=row.symbol,
                exchange=exchange,
                datetime=(bucket_close - duration).to_pydatetime(),
                interval=vnpy_interval,
                open_price=float(row.open),
                high_price=float(row.high),
                low_price=float(row.low),
                close_price=float(row.close),
                volume=float(row.volume),
                turnover=float(row.quote_volume),
                open_interest=0,
                gateway_name="VNpyNT",
            )
        )
    return bars


def to_alpha_frame(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """將 close-stamped bars 轉為 AlphaDataset 欄位並保留缺口列。"""
    if interval not in INTERVALS:
        raise ValueError(f"不支援的 interval：{interval}")
    duration = pd.Timedelta(minutes=INTERVALS[interval][1])
    exchange = getattr(Exchange, "BINANCE", Exchange.GLOBAL)
    timestamps = pd.to_datetime(df["ts"], utc=True)
    result = pd.DataFrame(
        {
            "datetime": timestamps.dt.tz_convert(None) - duration,
            "vt_symbol": df["symbol"].astype(str) + f".{exchange.value}",
            "open": pd.to_numeric(df["open"], errors="coerce").astype("float64"),
            "high": pd.to_numeric(df["high"], errors="coerce").astype("float64"),
            "low": pd.to_numeric(df["low"], errors="coerce").astype("float64"),
            "close": pd.to_numeric(df["close"], errors="coerce").astype("float64"),
            "volume": pd.to_numeric(df["volume"], errors="coerce").astype("float64"),
        }
    )
    quote_volume = pd.to_numeric(df["quote_volume"], errors="coerce").astype("float64")
    nonzero_volume = result["volume"].ne(0)
    vwap = result["close"].copy()
    vwap.loc[nonzero_volume] = (
        quote_volume.loc[nonzero_volume] / result.loc[nonzero_volume, "volume"]
    )
    result["vwap"] = vwap.astype("float64")
    return result[
        ["datetime", "vt_symbol", "open", "high", "low", "close", "volume", "vwap"]
    ]


def write_parquet_cache(df: pd.DataFrame, path: str | Path) -> None:
    """將 K 線快取寫入 Parquet。"""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(destination, index=False)


def read_parquet_cache(path: str | Path) -> pd.DataFrame:
    """讀取 Parquet K 線快取。"""
    return pd.read_parquet(path)


def to_alpha_lab(lab: AlphaLab, bars: list[BarData]) -> None:
    """寫入 AlphaLab；AlphaDataset 使用 turnover 與 volume 計算 vwap。"""
    grouped: dict[tuple[str, Interval], list[BarData]] = {}
    for bar in bars:
        grouped.setdefault((bar.vt_symbol, bar.interval), []).append(bar)
    for symbol_bars in grouped.values():
        lab.save_bar_data(symbol_bars)


def bars_to_alpha_frame(bars: list[BarData]) -> pd.DataFrame:
    """將 BarData 轉成 AlphaDataset 欄位，並以 close 補零成交量的 VWAP。"""
    rows = []
    for bar in bars:
        vwap = bar.turnover / bar.volume if bar.volume else bar.close_price
        rows.append(
            {
                "datetime": bar.datetime.replace(tzinfo=None),
                "vt_symbol": bar.vt_symbol,
                "open": bar.open_price,
                "high": bar.high_price,
                "low": bar.low_price,
                "close": bar.close_price,
                "volume": bar.volume,
                "vwap": vwap,
            }
        )
    return pd.DataFrame(rows)


def binance_usdtm_defaults(
    *,
    size: float = 1,
    rate: float = 0.0005,
    slippage: float = 0,
    pricetick: float | None = None,
    lot: float | None = None,
) -> dict[str, float | None]:
    """回傳 Binance USDT-M taker 費率與可覆寫的合約精度參數。"""
    return {
        "size": size,
        "rate": rate,
        "slippage": slippage,
        "pricetick": pricetick,
        "lot": lot,
    }
