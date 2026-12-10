from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import vnpy_nt.vision as vision_module
from vnpy_nt.vision import BinanceVisionLoader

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
_BASE_URL = "https://vision.test"


def _zip_csv(header: list[str] | None, rows: list[list[object]]) -> bytes:
    text = io.StringIO()
    if header is not None:
        text.write(",".join(header) + "\n")
    for row in rows:
        text.write(",".join(str(value) for value in row) + "\n")
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("data.csv", text.getvalue())
    return payload.getvalue()


def _kline_row(open_time: int, close: float) -> list[object]:
    return [
        open_time,
        close - 0.5,
        close + 1,
        close - 1,
        close,
        2,
        open_time + 59_999,
        close * 2,
        4,
        1,
        close,
        0,
    ]


def _checksum(url: str, blob: bytes) -> bytes:
    filename = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
    return f"{hashlib.sha256(blob).hexdigest()}  {filename}\n".encode()


def _mock_urlopen(monkeypatch, routes: dict[str, bytes]) -> list[str]:
    calls = []

    def opener_open(_opener, url: str, *args, **kwargs) -> io.BytesIO:
        calls.append(url)
        if url not in routes:
            raise urllib.error.HTTPError(url, 404, "missing", {}, None)
        return io.BytesIO(routes[url])

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", opener_open)
    return calls


def _loader(tmp_path: Path, **kwargs) -> BinanceVisionLoader:
    return BinanceVisionLoader(
        tmp_path,
        workers=2,
        timeout=1,
        base_url=_BASE_URL,
        **kwargs,
    )


def test_load_bars_detects_header_time_units_filters_and_caches(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-01-15", tz="UTC"),
    )
    month_url = f"{_BASE_URL}/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01.zip"
    blob = _zip_csv(
        _KLINE_COLUMNS,
        [
            _kline_row(1_704_067_200_000, 10),
            _kline_row(1_704_067_260_000_000, 20),
            _kline_row(1_704_067_260_000_000, 25),
            _kline_row(1_704_067_320_000, 30),
        ],
    )
    calls = _mock_urlopen(
        monkeypatch,
        {month_url: blob, f"{month_url}.CHECKSUM": _checksum(month_url, blob)},
    )
    loader = _loader(tmp_path)

    bars = loader.load_bars(
        ["BTCUSDT"],
        "2024-01-01 00:01:00+00:00",
        "2024-01-01 00:02:00+00:00",
    )

    assert len(bars) == 2
    assert bars["ts"].tolist() == [
        pd.Timestamp("2024-01-01 00:01", tz="UTC"),
        pd.Timestamp("2024-01-01 00:02", tz="UTC"),
    ]
    assert bars.loc[1, "close"] == 25
    assert str(bars["ts"].dtype) == "datetime64[ns, UTC]"
    assert bars.attrs["source"] == "binance_vision"
    assert (tmp_path / "klines_1m" / "BTCUSDT" / "2024-01.parquet").is_file()

    def no_network(*args, **kwargs):
        raise AssertionError("completed-month cache should avoid HTTP")

    monkeypatch.setattr(loader._vision_opener, "open", no_network)
    cached = loader.load_bars(
        ["BTCUSDT"],
        "2024-01-01 00:01:00+00:00",
        "2024-01-01 00:02:00+00:00",
    )
    pd.testing.assert_frame_equal(bars, cached)
    assert calls


def test_month_cacheability_starts_at_seven_day_boundary() -> None:
    month = pd.Period("2024-02", freq="M")
    threshold = month.end_time.tz_localize("UTC") + pd.Timedelta(days=7)

    assert not vision_module._month_cacheable(
        month,
        now=threshold - pd.Timedelta(nanoseconds=1),
    )
    assert vision_module._month_cacheable(month, now=threshold)


def test_partial_mature_daily_month_is_not_cached_and_retries(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-04-10", tz="UTC"),
    )
    month_url = f"{_BASE_URL}/data/futures/um/monthly/klines/ETHUSDT/1m/ETHUSDT-1m-2024-02.zip"
    day_url = f"{_BASE_URL}/data/futures/um/daily/klines/ETHUSDT/1m/ETHUSDT-1m-2024-02-01.zip"
    blob = _zip_csv(None, [_kline_row(1_706_745_600_000, 11)])
    calls = _mock_urlopen(
        monkeypatch,
        {day_url: blob, f"{day_url}.CHECKSUM": _checksum(day_url, blob)},
    )
    loader = _loader(tmp_path)

    for _ in range(2):
        loader.load_bars(
            ["ETHUSDT"],
            "2024-02-01 00:01:00+00:00",
            "2024-02-01 00:01:00+00:00",
        )

    assert not (tmp_path / "klines_1m" / "ETHUSDT" / "2024-02.parquet").exists()
    assert calls.count(month_url) == 2
    assert calls.count(day_url) == 2


def test_all_missing_mature_daily_month_is_cached_as_empty(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-04-10", tz="UTC"),
    )
    calls = _mock_urlopen(monkeypatch, {})
    loader = _loader(tmp_path)
    cache_path = tmp_path / "klines_1m" / "ETHUSDT" / "2024-02.parquet"

    first = loader.load_bars(
        ["ETHUSDT"],
        "2024-02-01 00:01:00+00:00",
        "2024-02-01 00:01:00+00:00",
    )
    request_count = len(calls)
    second = loader.load_bars(
        ["ETHUSDT"],
        "2024-02-01 00:01:00+00:00",
        "2024-02-01 00:01:00+00:00",
    )

    assert first.empty and second.empty
    assert cache_path.is_file()
    assert pd.read_parquet(cache_path).empty
    assert len(calls) == request_count


def test_missing_mature_funding_month_is_cached_as_empty(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-04-10", tz="UTC"),
    )
    calls = _mock_urlopen(monkeypatch, {})
    loader = _loader(tmp_path)
    cache_path = tmp_path / "funding" / "BTCUSDT" / "2024-02.parquet"

    first = loader.load_funding(
        ["BTCUSDT"],
        "2024-02-01 00:00:00+00:00",
        "2024-02-01 00:00:00+00:00",
    )
    request_count = len(calls)
    second = loader.load_funding(
        ["BTCUSDT"],
        "2024-02-01 00:00:00+00:00",
        "2024-02-01 00:00:00+00:00",
    )

    assert first.empty and second.empty
    assert cache_path.is_file()
    assert pd.read_parquet(cache_path).empty
    assert len(calls) == request_count


def test_funding_warns_for_unavailable_immature_months(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-03-05", tz="UTC"),
    )
    calls = _mock_urlopen(monkeypatch, {})

    with pytest.warns(RuntimeWarning, match="2024-02, 2024-03") as caught:
        funding = _loader(tmp_path, rest_funding=False).load_funding(
            ["BTCUSDT", "ETHUSDT"],
            "2024-02-01 00:00:00+00:00",
            "2024-03-01 00:00:00+00:00",
        )

    assert funding.empty
    assert len(caught) == 1
    assert all("/fapi/" not in url for url in calls)
    assert not list((tmp_path / "funding").rglob("*.parquet"))


def test_rest_funding_fallback_parses_intervals_and_is_not_cached(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-01-10", tz="UTC"),
    )
    month_url = (
        f"{_BASE_URL}/data/futures/um/monthly/fundingRate/BTCUSDT/"
        "BTCUSDT-fundingRate-2024-01.zip"
    )
    start_ms = pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000
    end_ms = pd.Timestamp("2024-01-10", tz="UTC").value // 1_000_000
    rest_url = (
        "https://rest.test/fapi/v1/fundingRate?"
        + urllib.parse.urlencode(
            {
                "symbol": "BTCUSDT",
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": 1000,
            }
        )
    )
    previous_url = (
        "https://rest.test/fapi/v1/fundingRate?"
        + urllib.parse.urlencode(
            {
                "symbol": "BTCUSDT",
                "startTime": start_ms - 3 * 24 * 60 * 60 * 1000,
                "endTime": start_ms - 1,
                "limit": 1000,
            }
        )
    )
    rows = [
        {"symbol": "BTCUSDT", "fundingTime": start_ms + 1, "fundingRate": "0.001"},
        {
            "symbol": "BTCUSDT",
            "fundingTime": start_ms + 8 * 60 * 60 * 1000 + 1,
            "fundingRate": "0.002",
        },
    ]
    calls = _mock_urlopen(
        monkeypatch,
        {
            rest_url: json.dumps(rows).encode(),
            previous_url: json.dumps([]).encode(),
        },
    )
    loader = _loader(tmp_path, rest_base_url="https://rest.test")

    funding = loader.load_funding(
        ["BTCUSDT"],
        "2024-01-01 00:00:00+00:00",
        "2024-01-10 00:00:00+00:00",
    )

    assert month_url in calls
    assert rest_url in calls
    assert previous_url in calls
    assert funding["calc_time"].tolist() == [
        pd.Timestamp("2024-01-01 00:00:00.001", tz="UTC"),
        pd.Timestamp("2024-01-01 08:00:00.001", tz="UTC"),
    ]
    assert funding["ts"].tolist() == [
        pd.Timestamp("2024-01-01 00:00", tz="UTC"),
        pd.Timestamp("2024-01-01 08:00", tz="UTC"),
    ]
    assert funding["funding_rate"].tolist() == [0.001, 0.002]
    assert funding["funding_interval_hours"].tolist() == [8.0, 8.0]
    assert not (tmp_path / "funding" / "BTCUSDT" / "2024-01.parquet").exists()


def test_rest_funding_uses_previous_settlement_interval_when_frequency_changes(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-01-10", tz="UTC"),
    )
    start_ms = pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000
    end_ms = pd.Timestamp("2024-01-10", tz="UTC").value // 1_000_000
    params = {
        "symbol": "BTCUSDT",
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": 1000,
    }
    previous_params = {
        "symbol": "BTCUSDT",
        "startTime": start_ms - 3 * 24 * 60 * 60 * 1000,
        "endTime": start_ms - 1,
        "limit": 1000,
    }
    rest_url = (
        "https://rest.test/fapi/v1/fundingRate?"
        + urllib.parse.urlencode(params)
    )
    previous_url = (
        "https://rest.test/fapi/v1/fundingRate?"
        + urllib.parse.urlencode(previous_params)
    )
    rows = [
        {
            "symbol": "BTCUSDT",
            "fundingTime": start_ms + 1,
            "fundingRate": "0.001",
        },
        {
            "symbol": "BTCUSDT",
            "fundingTime": start_ms + 4 * 60 * 60 * 1000 + 1,
            "fundingRate": "0.002",
        },
    ]
    previous_rows = [
        {
            "symbol": "BTCUSDT",
            "fundingTime": start_ms - 8 * 60 * 60 * 1000 + 1,
            "fundingRate": "0.003",
        }
    ]
    calls = _mock_urlopen(
        monkeypatch,
        {
            rest_url: json.dumps(rows).encode(),
            previous_url: json.dumps(previous_rows).encode(),
        },
    )

    funding = _loader(tmp_path, rest_base_url="https://rest.test").load_funding(
        ["BTCUSDT"],
        "2024-01-01 00:00:00+00:00",
        "2024-01-10 00:00:00+00:00",
    )

    assert previous_url in calls
    assert funding["funding_interval_hours"].tolist() == [8.0, 4.0]


def test_rest_funding_paginates_after_last_funding_time(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-01-02", tz="UTC"),
    )
    start_ms = pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000
    first_page = [
        {
            "symbol": "BTCUSDT",
            "fundingTime": start_ms + index + 1,
            "fundingRate": "0.001",
        }
        for index in range(1000)
    ]
    second_start = first_page[-1]["fundingTime"] + 1
    second_page = [
        {
            "symbol": "BTCUSDT",
            "fundingTime": second_start,
            "fundingRate": "0.002",
        }
    ]
    starts = []

    def opener_open(_opener, url: str, *args, **kwargs) -> io.BytesIO:
        if url.startswith(_BASE_URL):
            raise urllib.error.HTTPError(url, 404, "missing", {}, None)
        params = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        start = int(params["startTime"][0])
        starts.append(start)
        if start == start_ms:
            page = first_page
        elif start == second_start:
            page = second_page
        else:
            page = []
        return io.BytesIO(json.dumps(page).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", opener_open)
    funding = _loader(tmp_path, rest_base_url="https://rest.test").load_funding(
        ["BTCUSDT"],
        "2024-01-01 00:00:00+00:00",
        "2024-01-02 00:00:00+00:00",
    )

    assert len(funding) == 1001
    assert starts == [
        start_ms,
        second_start,
        start_ms - 3 * 24 * 60 * 60 * 1000,
    ]


@pytest.mark.parametrize("restricted_response", ["451", "json"])
def test_rest_funding_restricted_location_requires_proxy(
    monkeypatch,
    tmp_path,
    restricted_response,
) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-01-10", tz="UTC"),
    )

    def opener_open(_opener, url: str, *args, **kwargs) -> io.BytesIO:
        if url.startswith(_BASE_URL):
            raise urllib.error.HTTPError(url, 404, "missing", {}, None)
        if restricted_response == "451":
            raise urllib.error.HTTPError(url, 451, "restricted", {}, io.BytesIO(b""))
        payload = {
            "code": 0,
            "msg": "Service unavailable from a restricted location",
        }
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", opener_open)
    loader = _loader(
        tmp_path,
        rest_base_url="https://rest.test",
        rest_proxy="http://proxy.test:8899",
    )

    with pytest.raises(RuntimeError, match="rest_proxy or VNPY_NT_BINANCE_PROXY"):
        loader.load_funding(
            ["BTCUSDT"],
            "2024-01-01 00:00:00+00:00",
            "2024-01-10 00:00:00+00:00",
        )


def test_rest_funding_retries_429_after_retry_after(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-01-10", tz="UTC"),
    )
    sleeps = []
    attempts = []
    start_ms = pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000
    record = [
        {"symbol": "BTCUSDT", "fundingTime": start_ms + 1, "fundingRate": "0.001"}
    ]

    def opener_open(_opener, url: str, *args, **kwargs) -> io.BytesIO:
        if url.startswith(_BASE_URL):
            raise urllib.error.HTTPError(url, 404, "missing", {}, None)
        params = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if int(params["startTime"][0]) != start_ms:
            return io.BytesIO(b"[]")
        attempts.append(url)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(
                url,
                429,
                "rate limited",
                {"Retry-After": "3"},
                None,
            )
        return io.BytesIO(json.dumps(record).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", opener_open)
    monkeypatch.setattr(vision_module.time, "sleep", sleeps.append)
    funding = _loader(tmp_path, rest_base_url="https://rest.test").load_funding(
        ["BTCUSDT"],
        "2024-01-01 00:00:00+00:00",
        "2024-01-10 00:00:00+00:00",
    )

    assert len(funding) == 1
    assert len(attempts) == 2
    assert sleeps == [3.0]
    assert pd.isna(funding.loc[0, "funding_interval_hours"])


def test_rest_proxy_does_not_override_vision_https_proxy(
    monkeypatch,
    tmp_path,
) -> None:
    vision_proxy = "http://vision.proxy:8080"
    rest_proxy = "http://rest.proxy:8899"
    monkeypatch.setenv("HTTPS_PROXY", vision_proxy)
    loader = BinanceVisionLoader(
        tmp_path,
        timeout=1,
        rest_proxy=rest_proxy,
    )

    rest_handler = next(
        handler
        for handler in loader._rest_opener.handlers
        if isinstance(handler, urllib.request.ProxyHandler)
    )
    vision_handler = next(
        handler
        for handler in loader._vision_opener.handlers
        if isinstance(handler, urllib.request.ProxyHandler)
    )
    assert rest_handler.proxies == {"https": rest_proxy}
    assert vision_handler.proxies["https"] == vision_proxy
    assert vision_handler.proxies["https"] != rest_proxy


def test_monthly_404_falls_back_to_headerless_daily_and_skips_daily_404s(
    monkeypatch,
    tmp_path,
) -> None:
    month_url = f"{_BASE_URL}/data/futures/um/monthly/klines/ETHUSDT/1m/ETHUSDT-1m-2024-02.zip"
    day_url = f"{_BASE_URL}/data/futures/um/daily/klines/ETHUSDT/1m/ETHUSDT-1m-2024-02-01.zip"
    blob = _zip_csv(
        None,
        [
            _kline_row(1_706_745_600_000, 11),
            _kline_row(1_706_745_660_000, 12),
        ],
    )
    routes = {day_url: blob, f"{day_url}.CHECKSUM": _checksum(day_url, blob)}
    calls = _mock_urlopen(monkeypatch, routes)

    bars = _loader(tmp_path).load_bars(
        ["ETHUSDT"],
        "2024-02-01 00:01:00+00:00",
        "2024-02-01 00:01:00+00:00",
    )

    assert len(bars) == 1
    assert bars.loc[0, "ts"] == pd.Timestamp("2024-02-01 00:01", tz="UTC")
    assert month_url in calls
    assert day_url in calls
    assert calls.count(day_url) == 1


def test_checksum_mismatch_is_rejected(monkeypatch, tmp_path) -> None:
    month_url = f"{_BASE_URL}/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-03.zip"
    blob = _zip_csv(_KLINE_COLUMNS, [_kline_row(1_709_251_200_000, 10)])
    routes = {
        month_url: blob,
        f"{month_url}.CHECKSUM": f"{'0' * 64}  {Path(month_url).name}\n".encode(),
    }
    _mock_urlopen(monkeypatch, routes)

    with pytest.raises(ValueError, match="checksum mismatch"):
        _loader(tmp_path).load_bars(
            ["BTCUSDT"],
            "2024-03-01 00:01:00+00:00",
            "2024-03-01 00:01:00+00:00",
        )


def test_missing_checksum_warns_but_accepts_archive(monkeypatch, tmp_path) -> None:
    month_url = f"{_BASE_URL}/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-04.zip"
    blob = _zip_csv(_KLINE_COLUMNS, [_kline_row(1_711_929_600_000, 10)])
    _mock_urlopen(monkeypatch, {month_url: blob})

    with pytest.warns(RuntimeWarning, match="missing checksum"):
        bars = _loader(tmp_path).load_bars(
            ["BTCUSDT"],
            "2024-04-01 00:01:00+00:00",
            "2024-04-01 00:01:00+00:00",
        )

    assert len(bars) == 1


def test_unicode_symbol_is_quoted_in_vision_url(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        vision_module,
        "_now_utc",
        lambda: pd.Timestamp("2024-01-15", tz="UTC"),
    )
    symbol = "哈基米USDT"
    encoded_symbol = urllib.parse.quote(symbol, safe="")
    month_url = (
        f"{_BASE_URL}/data/futures/um/monthly/klines/{encoded_symbol}/1m/"
        f"{encoded_symbol}-1m-2024-01.zip"
    )
    blob = _zip_csv(_KLINE_COLUMNS, [_kline_row(1_704_067_200_000, 10)])
    calls = _mock_urlopen(
        monkeypatch,
        {month_url: blob, f"{month_url}.CHECKSUM": _checksum(month_url, blob)},
    )

    bars = _loader(tmp_path).load_bars(
        [symbol],
        "2024-01-01 00:01:00+00:00",
        "2024-01-01 00:01:00+00:00",
    )

    assert bars.loc[0, "symbol"] == symbol
    assert month_url in calls
    assert (
        tmp_path / "klines_1m" / symbol / "2024-01.parquet"
    ).is_file()


def test_funding_timestamp_is_floored_but_calc_time_is_preserved(
    monkeypatch,
    tmp_path,
) -> None:
    month_url = (
        f"{_BASE_URL}/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2024-01.zip"
    )
    blob = _zip_csv(
        _FUNDING_COLUMNS,
        [[1_704_067_245_000, 8, 0.0001]],
    )
    _mock_urlopen(
        monkeypatch,
        {month_url: blob, f"{month_url}.CHECKSUM": _checksum(month_url, blob)},
    )

    funding = _loader(tmp_path).load_funding(
        ["BTCUSDT"],
        "2024-01-01 00:00:00+00:00",
        "2024-01-01 00:01:00+00:00",
    )

    assert funding.loc[0, "ts"] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert funding.loc[0, "calc_time"] == pd.Timestamp("2024-01-01 00:00:45", tz="UTC")
    assert funding.loc[0, "funding_interval_hours"] == 8
    assert funding.loc[0, "funding_rate"] == pytest.approx(0.0001)


def test_list_symbols_follows_s3_markers_and_filters_symbols(monkeypatch, tmp_path) -> None:
    prefix = "data/futures/um/monthly/klines/"
    next_marker = f"{prefix}BTCUSDT/"
    first_page = (
        "<ListBucketResult><Prefix>data/futures/um/monthly/klines/</Prefix>"
        f"<CommonPrefixes><Prefix>{next_marker}</Prefix></CommonPrefixes>"
        f"<CommonPrefixes><Prefix>{prefix}BTCBUSD/</Prefix></CommonPrefixes>"
        f"<CommonPrefixes><Prefix>{prefix}BTCUSDT_240329/</Prefix></CommonPrefixes>"
        f"<CommonPrefixes><Prefix>{prefix}哈基米USDT/</Prefix></CommonPrefixes>"
        f"<IsTruncated>true</IsTruncated><NextMarker>{next_marker}</NextMarker>"
        "</ListBucketResult>"
    ).encode()
    second_page = (
        "<ListBucketResult>"
        f"<CommonPrefixes><Prefix>{prefix}ETHUSDT/</Prefix></CommonPrefixes>"
        f"<CommonPrefixes><Prefix>{prefix}1000SHIBUSDT/</Prefix></CommonPrefixes>"
        "<IsTruncated>false</IsTruncated></ListBucketResult>"
    ).encode()
    calls = []

    def opener_open(_opener, url: str, *args, **kwargs) -> io.BytesIO:
        calls.append(url)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if query.get("marker") == [next_marker]:
            return io.BytesIO(second_page)
        return io.BytesIO(first_page)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", opener_open)
    symbols = _loader(tmp_path).list_symbols()

    assert symbols == ["1000SHIBUSDT", "BTCUSDT", "ETHUSDT", "哈基米USDT"]
    assert "BTCUSDT_240329" not in symbols
    assert len(calls) == 2
    assert urllib.parse.parse_qs(urllib.parse.urlparse(calls[0]).query)["prefix"] == [prefix]


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("VNPY_NT_NETWORK_TESTS") != "1",
    reason="set VNPY_NT_NETWORK_TESTS=1 to enable the real Binance Vision test",
)
def test_real_binance_vision_btcusdt_january_2024(tmp_path) -> None:
    bars = BinanceVisionLoader(tmp_path).load_bars(
        ["BTCUSDT"],
        "2024-01-01 00:01:00+00:00",
        "2024-02-01 00:00:00+00:00",
    )

    assert not bars.empty
    assert bars["ts"].min() == pd.Timestamp("2024-01-01 00:01", tz="UTC")
    assert bars["ts"].max() <= pd.Timestamp("2024-02-01 00:00", tz="UTC")


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("VNPY_NT_NETWORK_TESTS") != "1"
    or not os.environ.get("VNPY_NT_BINANCE_PROXY"),
    reason=(
        "set VNPY_NT_NETWORK_TESTS=1 and VNPY_NT_BINANCE_PROXY to enable "
        "the real Binance REST funding test"
    ),
)
def test_real_binance_rest_btcusdt_current_month_funding(tmp_path) -> None:
    now = pd.Timestamp.now(tz="UTC")
    start = now.normalize().replace(day=1)
    funding = BinanceVisionLoader(tmp_path).load_funding(["BTCUSDT"], start, now)

    assert not funding.empty
    assert funding["symbol"].eq("BTCUSDT").all()
