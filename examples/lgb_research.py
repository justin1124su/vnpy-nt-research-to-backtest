"""以合成非線性資料比較 LightGBM 與線性 walk-forward alpha。"""

from __future__ import annotations

import numpy as np
from vnpy_nt.research import (
    LgbAlphaPipeline,
    LinearAlphaPipeline,
    WalkForwardSplitter,
    factor_report,
)

from examples._synthetic import bars_frame, make_bars


def main() -> None:
    symbols = [f"COIN{index:02d}USDT" for index in range(30)]
    data = bars_frame(make_bars(symbols, 220, seed=19)).sort_values(
        ["datetime", "vt_symbol"]
    )
    data["x1"] = data.groupby("vt_symbol", sort=False)["close"].pct_change().fillna(0)
    rng = np.random.default_rng(19)
    data["x2"] = rng.normal(size=len(data))
    absolute_x1 = data["x1"].abs()
    data["label"] = (
        absolute_x1
        - absolute_x1.groupby(data["datetime"]).transform("mean")
        + rng.normal(scale=0.002, size=len(data))
    )
    base_close = data.groupby("vt_symbol", sort=False)["close"].transform("first")
    one_step_return = (
        data.groupby("vt_symbol", sort=False)["label"].shift(1).fillna(0) * 0.01
    )
    growth = (1 + one_step_return).groupby(data["vt_symbol"], sort=False).cumprod()
    data["close"] = base_close * growth

    splitter = WalkForwardSplitter(
        train_len=100,
        test_len=30,
        step=30,
        label_horizon=1,
        min_train=80,
    )
    lgb_result = LgbAlphaPipeline(
        splitter,
        params={"num_threads": 1},
        num_boost_round=250,
        valid_len=10,
    ).run(data, ["x1", "x2"])
    linear_result = LinearAlphaPipeline(
        splitter,
        ic_min=0,
    ).run(data, ["x1", "x2"])

    closes = data[["datetime", "vt_symbol", "close"]]
    for name, signals in [
        ("LightGBM", lgb_result.signals),
        ("Linear", linear_result.signals),
    ]:
        report = factor_report(
            signals.rename(columns={"signal": "factor"}),
            closes,
            horizon=1,
        )
        print(f"{name} OOS RankIC mean={report.summary['rank_ic']['mean']:.4f}")


if __name__ == "__main__":
    main()
