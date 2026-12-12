# e2e：真實資料完整流程

結果和判定見 [../REPORT.md](../REPORT.md)。

| 檔案 | 用途 |
|---|---|
| `01_data.py` | 從 Binance Vision 下載 1m K 線與 funding，清洗後重採樣成 1d／1h parquet |
| `02_research.py` | snapshot、封存 holdout、PIT universe、因子 registry 與擾動檢查、因子報告、Linear／LGB WF、研究段回測 |
| `03_holdout.py` | 對封存的 holdout 評估一次（`evaluate_holdout`，跑過就會標記已評估） |
| `04_allocation.py` | 研究段比較 equal／inverse_vol／risk_parity／hrp，加與不加 `RiskOverlay` vol target（不讀 holdout） |
| `05_combine.py` | 研究段比較 ridge 跟 equal／rank_ic／icir／sharpe 因子合成（整段與最近 90 天估權重）；預設循序執行，設定 `E2E_COMBINE_JOBS=8` 可平行（每個 worker 約需 2 GB 記憶體，不讀 holdout） |
| `diag_alpha.py` | 研究段 Alpha 的 funding／持倉診斷 |
| `e2e_lib.py` | 共用設定（universe、WF、模型、成本參數）與回測函式 |
| `strategies.py` | `XsLongShortStrategy`（截面多空）與 `FastInitDoubleMaStrategy`（CTA） |
| `hypotheses/` | 回測前必須通過的 HYPOTHESIS 檔 |
| `results/` | 各階段輸出（JSON、每日 PnL CSV、OOS signal parquet） |
| `logs/` | 實際執行的 log（路徑已改成 `<vnpy-nt>`／`<e2e>`） |
| `holdout/` | holdout lock 檔（SHA256） |
| `trials_log.csv` | 自動記錄的每次實驗 |

## 重跑

```bash
# 在 repo 根目錄
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e '.[dev]'
source .venv/bin/activate
cd e2e
python 01_data.py 32                       # 下載＋清洗；1m 快取放在 E2E_CACHE（預設 ~/data/vision）
VNPY_NT_TRIALS_LOG=$PWD/trials_log.csv VNPY_NT_REQUIRE_HYPOTHESIS=1 python 02_research.py
VNPY_NT_TRIALS_LOG=$PWD/trials_log.csv VNPY_NT_REQUIRE_HYPOTHESIS=1 python 03_holdout.py
VNPY_NT_TRIALS_LOG=$PWD/trials_log.csv VNPY_NT_REQUIRE_HYPOTHESIS=1 python 04_allocation.py
VNPY_NT_TRIALS_LOG=$PWD/trials_log.csv VNPY_NT_REQUIRE_HYPOTHESIS=1 python 05_combine.py
```

全新重跑前先刪除附帶的 `holdout/`、`results/`、`snapshots/` 與 `trials_log.csv`：附帶的 lock 檔沒有對應的封存資料，`02_research.py` 會直接報錯。`E2E_WORKERS` 控制平行度（預設 32）。重跑會產生新的 snapshot 和 holdout，不會跟這裡附的結果完全一樣：Vision 檔案可能更新，而且 holdout 只能評估一次。
