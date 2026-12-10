"""Demonstrate post-hoc funding and impact overlays on synthetic results."""

from __future__ import annotations

from datetime import date

import pandas as pd
from vnpy.trader.constant import Direction, Exchange, Offset
from vnpy.trader.object import TradeData
from vnpy_nt.costs import apply_costs, cost_sensitivity, funding_cashflows, impact_costs


def main() -> None:
    trade = TradeData(
        symbol="BTCUSDT",
        exchange=Exchange.GLOBAL,
        orderid="1",
        tradeid="1",
        direction=Direction.LONG,
        offset=Offset.OPEN,
        price=100.0,
        volume=1.0,
        datetime=pd.Timestamp("2024-01-01 23:59", tz="UTC").to_pydatetime(),
        gateway_name="EXAMPLE",
    )
    bars = pd.DataFrame(
        [
            {
                "symbol": "BTCUSDT",
                "ts": pd.Timestamp("2024-01-02 00:00", tz="UTC"),
                "close": 100.0,
                "quote_volume": 10_000.0,
            }
        ]
    )
    funding = pd.DataFrame(
        [
            {
                "symbol": "BTCUSDT",
                "ts": pd.Timestamp("2024-01-02 00:00", tz="UTC"),
                "calc_time": pd.Timestamp("2024-01-02 00:00", tz="UTC"),
                "funding_rate": 0.001,
            }
        ]
    )
    funding_rows = funding_cashflows(
        [trade],
        funding,
        bars,
        sizes={"BTCUSDT.GLOBAL": 1.0},
        interval="1m",
    )
    impact_rows = impact_costs(
        [trade],
        bars,
        sizes=1.0,
        coef=0.5,
        interval="1m",
    )
    daily = pd.DataFrame(
        {
            "total_pnl": [120.0],
            "net_pnl": [118.0],
            "commission": [1.0],
            "slippage": [1.0],
        },
        index=pd.Index([date(2024, 1, 1)], name="date"),
    )
    adjusted = apply_costs(daily, funding=funding_rows, impact=impact_rows)

    print("Funding cashflows")
    print(funding_rows.to_string(index=False))
    print("Impact costs")
    print(impact_rows.to_string(index=False))
    print("Daily PnL with overlays")
    print(adjusted.to_string())
    print("Cost sensitivity")
    print(cost_sensitivity(adjusted, capital=10_000).to_string())


if __name__ == "__main__":
    main()
