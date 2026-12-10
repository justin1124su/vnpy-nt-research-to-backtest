import os

import pandas as pd
import pytest
from vnpy_nt.data import ClickHouseBarLoader


@pytest.mark.integration
@pytest.mark.skipif(not os.getenv("CH_TEST_HOST"), reason="CH_TEST_HOST 未設定")
def test_clickhouse_read_query() -> None:
    loader = ClickHouseBarLoader(
        host=os.environ["CH_TEST_HOST"],
        port=int(os.getenv("CH_TEST_PORT", "8123")),
        user=os.getenv("CH_TEST_USER", "default"),
        password=os.getenv("CH_TEST_PASSWORD", ""),
        database=os.getenv("CH_TEST_DATABASE", "crypto"),
    )
    frame = loader.load(
        [os.getenv("CH_TEST_SYMBOL", "BTCUSDT")],
        pd.to_datetime(os.getenv("CH_TEST_T0", "2024-01-01"), utc=True),
        pd.to_datetime(os.getenv("CH_TEST_T1", "2024-01-02"), utc=True),
    )

    assert list(frame.columns) == [
        "symbol",
        "ts",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
    ]
