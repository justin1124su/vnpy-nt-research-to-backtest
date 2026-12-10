"""Read-only Binance Vision downloads for USDT-M bars and funding rates."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]
_FUNDING_COLUMNS = ["calc_time", "funding_interval_hours", "last_funding_rate"]
_BAR_OUTPUT_COLUMNS = [
    "symbol",
    "ts",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
]
_FUNDING_OUTPUT_COLUMNS = [
    "symbol",
    "ts",
    "calc_time",
    "funding_rate",
    "funding_interval_hours",
]
_SYMBOL_PATTERN = re.compile(r"[^\s/_]+USDT\Z")


def _utc_timestamp(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _month_periods(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    offset: pd.Timedelta | None = None,
) -> pd.PeriodIndex:
    offset = pd.Timedelta(0) if offset is None else offset
    first = (start - offset).tz_convert("UTC").tz_localize(None).to_period("M")
    last = (end - offset).tz_convert("UTC").tz_localize(None).to_period("M")
    return pd.period_range(first, last, freq="M")


def _now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _month_cacheable(
    month: pd.Period,
    *,
    now: object | None = None,
) -> bool:
    now_utc = _utc_timestamp(now) if now is not None else _now_utc()
    month_end = month.end_time.tz_localize("UTC")
    return now_utc >= month_end + pd.Timedelta(days=7)


def _epoch_timestamps(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    timestamps = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    present = numeric.notna()
    microseconds = present & numeric.gt(1e14)
    milliseconds = present & ~microseconds
    if microseconds.any():
        timestamps.loc[microseconds] = pd.to_datetime(
            numeric.loc[microseconds].astype("int64"),
            unit="us",
            utc=True,
        )
    if milliseconds.any():
        timestamps.loc[milliseconds] = pd.to_datetime(
            numeric.loc[milliseconds].astype("int64"),
            unit="ms",
            utc=True,
        )
    return timestamps


def _empty_frame(columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(columns=columns)
    for column in ("ts", "calc_time"):
        if column in frame:
            frame[column] = pd.Series(dtype="datetime64[ns, UTC]")
    return frame


def _read_zip_csv(blob: bytes, default_columns: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("Vision archive contains no CSV file")
        with archive.open(csv_names[0]) as source:
            frame = pd.read_csv(source, header=None, dtype=str)
    if frame.empty:
        return pd.DataFrame(columns=default_columns)
    first_cell = str(frame.iat[0, 0]).strip().lstrip("\ufeff").lower()
    if first_cell in {"open_time", "calc_time"}:
        columns = [str(value).strip().lstrip("\ufeff").lower() for value in frame.iloc[0]]
        frame = frame.iloc[1:].reset_index(drop=True)
    else:
        columns = default_columns[: frame.shape[1]]
    if len(columns) < frame.shape[1]:
        columns.extend(f"extra_{index}" for index in range(frame.shape[1] - len(columns)))
    frame.columns = columns
    return frame


class BinanceVisionLoader:
    """Download and cache 1m Binance USDT-M klines and funding-rate archives."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        workers: int = 8,
        timeout: float = 60,
        base_url: str = "https://data.binance.vision",
        rest_funding: bool = True,
        rest_proxy: str | None = None,
        rest_base_url: str = "https://fapi.binance.com",
    ) -> None:
        if workers <= 0 or timeout <= 0:
            raise ValueError("workers and timeout must be positive")
        self.cache_dir = Path(cache_dir)
        self.workers = workers
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
        self.rest_funding = rest_funding
        self.rest_proxy = (
            rest_proxy
            if rest_proxy is not None
            else os.environ.get("VNPY_NT_BINANCE_PROXY")
        )
        self.rest_base_url = rest_base_url.rstrip("/")
        self._vision_opener = urllib.request.build_opener()
        rest_handlers = (
            [urllib.request.ProxyHandler({"https": self.rest_proxy})]
            if self.rest_proxy
            else []
        )
        self._rest_opener = urllib.request.build_opener(*rest_handlers)

    def _get(self, url: str) -> bytes | None:
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                with self._vision_opener.open(url, timeout=self.timeout) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return None
                last_error = error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                last_error = error
            if attempt < 3:
                time.sleep(0.1 * (2**attempt))
        raise RuntimeError(f"failed to download {url}") from last_error

    @staticmethod
    def _retry_after_seconds(error: urllib.error.HTTPError) -> float:
        value = error.headers.get("Retry-After") if error.headers else None
        if value is None:
            return 1.0
        try:
            return max(float(value), 0.0)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError):
                return 1.0
            retry_at = pd.Timestamp(retry_at)
            if retry_at.tzinfo is None:
                retry_at = retry_at.tz_localize("UTC")
            return max(
                (retry_at.tz_convert("UTC") - _now_utc()).total_seconds(),
                0.0,
            )

    def _rest_get_funding_page(self, params: dict[str, object]) -> list[dict[str, object]]:
        url = f"{self.rest_base_url}/fapi/v1/fundingRate?{urllib.parse.urlencode(params)}"
        retries = 0
        while True:
            try:
                with self._rest_opener.open(url, timeout=self.timeout) as response:
                    payload = response.read()
            except urllib.error.HTTPError as error:
                if error.code == 451:
                    raise RuntimeError(
                        "Binance REST funding is restricted from this location; "
                        "configure rest_proxy or VNPY_NT_BINANCE_PROXY"
                    ) from error
                if error.code in {418, 429} and retries < 4:
                    retries += 1
                    time.sleep(self._retry_after_seconds(error))
                    continue
                raise

            data = json.loads(payload)
            if (
                isinstance(data, dict)
                and data.get("code") == 0
                and "restricted location" in str(data.get("msg", "")).lower()
            ):
                raise RuntimeError(
                    "Binance REST funding is restricted from this location; "
                    "configure rest_proxy or VNPY_NT_BINANCE_PROXY"
                )
            if not isinstance(data, list):
                raise ValueError("Binance REST funding response must be a list")
            return data

    def _load_rest_funding(
        self,
        symbol: str,
        month: pd.Period,
    ) -> pd.DataFrame:
        now = _now_utc()
        start = month.start_time.tz_localize("UTC")
        end = min(month.end_time.tz_localize("UTC"), now)
        if end < start:
            return _empty_frame(_FUNDING_OUTPUT_COLUMNS)
        start_ms = start.value // 1_000_000
        end_ms = end.value // 1_000_000
        next_start_ms = start_ms
        records = []
        while next_start_ms <= end_ms:
            page = self._rest_get_funding_page(
                {
                    "symbol": symbol,
                    "startTime": next_start_ms,
                    "endTime": end_ms,
                    "limit": 1000,
                }
            )
            if not page:
                break
            records.extend(page)
            if len(page) < 1000:
                break
            last_funding_ms = max(int(record["fundingTime"]) for record in page)
            next_start_ms = last_funding_ms + 1
        if not records:
            return _empty_frame(_FUNDING_OUTPUT_COLUMNS)

        previous_page = self._rest_get_funding_page(
            {
                "symbol": symbol,
                "startTime": start_ms - 3 * 24 * 60 * 60 * 1000,
                "endTime": start_ms - 1,
                "limit": 1000,
            }
        )
        previous_timestamp = None
        if previous_page:
            previous_ms = max(int(record["fundingTime"]) for record in previous_page)
            previous_timestamp = pd.to_datetime(previous_ms, unit="ms", utc=True).floor("min")

        frame = pd.DataFrame(records)
        frame["calc_time"] = pd.to_datetime(
            pd.to_numeric(frame["fundingTime"], errors="raise"),
            unit="ms",
            utc=True,
        )
        frame["funding_rate"] = pd.to_numeric(frame["fundingRate"], errors="raise")
        frame = frame.sort_values("calc_time", kind="stable").reset_index(drop=True)
        frame["ts"] = frame["calc_time"].dt.floor("min").dt.as_unit("ns")
        intervals = frame["ts"].diff().dt.total_seconds().div(3600)
        if previous_timestamp is not None:
            intervals.iloc[0] = (
                frame.loc[0, "ts"] - previous_timestamp
            ).total_seconds() / 3600
        elif len(frame) > 1:
            intervals.iloc[0] = (
                frame.loc[1, "ts"] - frame.loc[0, "ts"]
            ).total_seconds() / 3600
        frame["funding_interval_hours"] = intervals
        frame["symbol"] = symbol
        return frame[_FUNDING_OUTPUT_COLUMNS].reset_index(drop=True)

    def _download_zip(self, url: str) -> bytes | None:
        blob = self._get(url)
        if blob is None:
            return None
        checksum = self._get(f"{url}.CHECKSUM")
        if checksum is None:
            warnings.warn(
                f"missing checksum for {url}; accepting archive without verification",
                RuntimeWarning,
                stacklevel=2,
            )
            return blob
        fields = checksum.decode("utf-8").strip().split()
        filename = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
        digest = hashlib.sha256(blob).hexdigest()
        if len(fields) < 2 or fields[0].lower() != digest or fields[1] != filename:
            raise ValueError(f"checksum mismatch for {url}")
        return blob

    @staticmethod
    def _normalize_symbols(symbols: list[str] | tuple[str, ...]) -> list[str]:
        result = []
        for value in symbols:
            symbol = str(value).strip().upper()
            if not _SYMBOL_PATTERN.fullmatch(symbol):
                raise ValueError(f"unsupported USDT-M symbol: {value}")
            if symbol not in result:
                result.append(symbol)
        return result

    @staticmethod
    def _read_cache(path: Path, *, cacheable: bool) -> pd.DataFrame | None:
        if cacheable and path.is_file():
            return pd.read_parquet(path)
        return None

    def _month_url(self, relative_path: str) -> str:
        return f"{self.base_url}/data/futures/um/{relative_path}"

    def _parse_klines(self, blob: bytes, symbol: str) -> pd.DataFrame:
        frame = _read_zip_csv(blob, _KLINE_COLUMNS)
        required = set(_KLINE_COLUMNS[:11])
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"kline CSV is missing columns: {', '.join(sorted(missing))}")
        frame = frame.copy()
        frame["ts"] = _epoch_timestamps(frame["open_time"]) + pd.Timedelta(minutes=1)
        frame = frame.loc[frame["ts"].notna()].copy()
        for column in _BAR_OUTPUT_COLUMNS[2:]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["symbol"] = symbol
        return frame[_BAR_OUTPUT_COLUMNS].reset_index(drop=True)

    def _parse_funding(self, blob: bytes, symbol: str) -> pd.DataFrame:
        frame = _read_zip_csv(blob, _FUNDING_COLUMNS)
        required = set(_FUNDING_COLUMNS)
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"funding CSV is missing columns: {', '.join(sorted(missing))}")
        result = pd.DataFrame(
            {
                "calc_time": _epoch_timestamps(frame["calc_time"]),
                "funding_rate": pd.to_numeric(frame["last_funding_rate"], errors="coerce"),
                "funding_interval_hours": pd.to_numeric(
                    frame["funding_interval_hours"],
                    errors="coerce",
                ),
            }
        )
        result = result.loc[result["calc_time"].notna()].copy()
        result["ts"] = result["calc_time"].dt.floor("min").dt.as_unit("ns")
        result["symbol"] = symbol
        return result[_FUNDING_OUTPUT_COLUMNS].reset_index(drop=True)

    def _load_kline_month(
        self,
        symbol: str,
        month: pd.Period,
        *,
        cacheable: bool,
    ) -> pd.DataFrame:
        cache_path = self.cache_dir / "klines_1m" / symbol / f"{month}.parquet"
        cached = self._read_cache(cache_path, cacheable=True)
        if cached is not None:
            return cached
        month_string = str(month)
        encoded_symbol = urllib.parse.quote(symbol, safe="")
        monthly_relative = (
            f"monthly/klines/{encoded_symbol}/1m/"
            f"{encoded_symbol}-1m-{month_string}.zip"
        )
        blob = self._download_zip(self._month_url(monthly_relative))
        if blob is not None:
            frame = self._parse_klines(blob, symbol)
            should_cache = True
        else:
            start = month.start_time.tz_localize("UTC")
            end = month.end_time.tz_localize("UTC").normalize()
            days = pd.date_range(start, end, freq="D")
            daily_frames = []
            for day in days:
                date_string = day.strftime("%Y-%m-%d")
                relative = (
                    f"daily/klines/{encoded_symbol}/1m/"
                    f"{encoded_symbol}-1m-{date_string}.zip"
                )
                day_blob = self._download_zip(self._month_url(relative))
                if day_blob is not None:
                    daily_frames.append(self._parse_klines(day_blob, symbol))
            all_days_available = len(daily_frames) == len(days)
            all_days_missing = not daily_frames
            should_cache = cacheable and (all_days_available or all_days_missing)
            frame = (
                pd.concat(daily_frames, ignore_index=True)
                if daily_frames
                else _empty_frame(_BAR_OUTPUT_COLUMNS)
            )
        if should_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(cache_path, index=False)
        return frame

    def _load_funding_month(
        self,
        symbol: str,
        month: pd.Period,
        *,
        cacheable: bool,
    ) -> tuple[pd.DataFrame, bool]:
        cache_path = self.cache_dir / "funding" / symbol / f"{month}.parquet"
        cached = self._read_cache(cache_path, cacheable=True)
        if cached is not None:
            return cached, False
        encoded_symbol = urllib.parse.quote(symbol, safe="")
        relative = (
            f"monthly/fundingRate/{encoded_symbol}/"
            f"{encoded_symbol}-fundingRate-{month}.zip"
        )
        blob = self._download_zip(self._month_url(relative))
        if blob is not None:
            frame = self._parse_funding(blob, symbol)
            missing = False
            should_cache = True
        elif not cacheable and self.rest_funding:
            frame = self._load_rest_funding(symbol, month)
            missing = frame.empty
            should_cache = False
        else:
            frame = _empty_frame(_FUNDING_OUTPUT_COLUMNS)
            missing = True
            should_cache = cacheable
        if should_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(cache_path, index=False)
        return frame, missing

    def list_symbols(self, kind: str = "klines") -> list[str]:
        """List USDT symbols, including symbols with delisted archive history."""
        if kind not in {"klines", "fundingRate"}:
            raise ValueError("kind must be 'klines' or 'fundingRate'")
        prefix = f"data/futures/um/monthly/{kind}/"
        marker = ""
        symbols = set()
        while True:
            query = urllib.parse.urlencode(
                {"prefix": prefix, "delimiter": "/", **({"marker": marker} if marker else {})}
            )
            response = self._get(f"{_LIST_URL}?{query}")
            if response is None:
                raise RuntimeError("Binance Vision S3 listing returned 404")
            root = ElementTree.fromstring(response)
            common_prefixes = [
                element.text or ""
                for element in root.iter()
                if element.tag.rsplit("}", maxsplit=1)[-1] == "Prefix"
            ]
            for item in common_prefixes:
                if item.startswith(prefix):
                    symbol = item[len(prefix) :].strip("/").split("/", maxsplit=1)[0]
                    if _SYMBOL_PATTERN.fullmatch(symbol):
                        symbols.add(symbol)
            is_truncated = any(
                (element.text or "").lower() == "true"
                for element in root.iter()
                if element.tag.rsplit("}", maxsplit=1)[-1] == "IsTruncated"
            )
            if not is_truncated:
                return sorted(symbols)
            next_marker = next(
                (
                    element.text
                    for element in root.iter()
                    if element.tag.rsplit("}", maxsplit=1)[-1] == "NextMarker"
                ),
                None,
            )
            if not next_marker:
                if not common_prefixes:
                    raise RuntimeError("truncated S3 listing is missing NextMarker")
                next_marker = common_prefixes[-1]
            marker = next_marker

    def load_bars(
        self,
        symbols: list[str] | tuple[str, ...],
        start: object,
        end: object,
    ) -> pd.DataFrame:
        """Load inclusive-range 1m klines as UTC close-stamped rows."""
        start_ts = _utc_timestamp(start)
        end_ts = _utc_timestamp(end)
        if start_ts > end_ts:
            raise ValueError("start must not be later than end")
        requested = self._normalize_symbols(symbols)
        months = _month_periods(
            start_ts,
            end_ts,
            offset=pd.Timedelta(minutes=1),
        )
        now_utc = _now_utc()

        def load_symbol(symbol: str) -> pd.DataFrame:
            frames = [
                self._load_kline_month(
                    symbol,
                    month,
                    cacheable=_month_cacheable(month, now=now_utc),
                )
                for month in months
            ]
            return (
                pd.concat(frames, ignore_index=True)
                if frames
                else _empty_frame(_BAR_OUTPUT_COLUMNS)
            )

        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            frames = list(executor.map(load_symbol, requested))
        result = (
            pd.concat(frames, ignore_index=True) if frames else _empty_frame(_BAR_OUTPUT_COLUMNS)
        )
        if not result.empty:
            result = result.loc[result["ts"].between(start_ts, end_ts, inclusive="both")]
            result = result.drop_duplicates(["symbol", "ts"], keep="last").sort_values(
                ["symbol", "ts"],
                kind="stable",
            )
            result["ts"] = pd.to_datetime(result["ts"], utc=True).dt.as_unit("ns")
            result = result.reset_index(drop=True)
        result.attrs["source"] = "binance_vision"
        return result

    def load_funding(
        self,
        symbols: list[str] | tuple[str, ...],
        start: object,
        end: object,
    ) -> pd.DataFrame:
        """Load monthly funding settlements in an inclusive UTC calculation-time range."""
        start_ts = _utc_timestamp(start)
        end_ts = _utc_timestamp(end)
        if start_ts > end_ts:
            raise ValueError("start must not be later than end")
        requested = self._normalize_symbols(symbols)
        months = _month_periods(start_ts, end_ts)
        now_utc = _now_utc()

        def load_symbol(symbol: str) -> tuple[pd.DataFrame, set[str]]:
            frames = []
            missing_months = set()
            for month in months:
                cacheable = _month_cacheable(month, now=now_utc)
                frame, missing = self._load_funding_month(
                    symbol,
                    month,
                    cacheable=cacheable,
                )
                frames.append(frame)
                if missing and not cacheable:
                    missing_months.add(str(month))
            result = (
                pd.concat(frames, ignore_index=True)
                if frames
                else _empty_frame(_FUNDING_OUTPUT_COLUMNS)
            )
            return result, missing_months

        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            loaded = list(executor.map(load_symbol, requested))
        frames = [frame for frame, _ in loaded]
        missing_months = sorted(
            {month for _, missing in loaded for month in missing}
        )
        if missing_months:
            warnings.warn(
                "funding monthly archive not yet available for month(s): "
                + ", ".join(missing_months),
                RuntimeWarning,
                stacklevel=2,
            )
        result = (
            pd.concat(frames, ignore_index=True)
            if frames
            else _empty_frame(_FUNDING_OUTPUT_COLUMNS)
        )
        if not result.empty:
            result = result.loc[result["calc_time"].between(start_ts, end_ts, inclusive="both")]
            result = result.drop_duplicates(["symbol", "calc_time"], keep="last").sort_values(
                ["symbol", "calc_time"],
                kind="stable",
            )
            result["ts"] = pd.to_datetime(result["ts"], utc=True).dt.as_unit("ns")
            result["calc_time"] = pd.to_datetime(result["calc_time"], utc=True).dt.as_unit("ns")
            result = result.reset_index(drop=True)
        result.attrs["source"] = "binance_vision"
        return result
