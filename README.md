> **審閱說明**：這個 repo 是 [vnpy-nt](#vnpy-nt) 的公開版本，附上一次真實資料完整流程。
> - 完整流程報告：[REPORT.md](REPORT.md)
> - e2e 腳本、輸出與 log：[e2e/](e2e/)
> - 測試：`pytest -q`，Rust 核心在 `crates/`
> - 程式碼版本：vnpy-nt main @ `704184a`（已合併 #10 下市處理、#11 `cost_sensitivity` 計入下市成本、#12 組合風控 `RiskOverlay`、#13 滾動 HRP、#15 線性因子合成 equal／rank_ic／icir／sharpe、#16 多因子篩選修正、#17 CI）
> - REPORT.md 主流程與 holdout 結果是在 #12、#13 合併前跑的，組合是 risk parity、無 vol target。組合方法比較（`e2e/04_allocation.py`）和線性因子合成比較（`e2e/05_combine.py`）是之後另外補跑的研究段比較，沒有讀 holdout；05 是用 `704184a` 重跑的結果，池外列的因子和 label 都已遮蔽（vnpy-nt PR #18 合併前的 e2e 版本）。

# vnpy-nt

`vnpy-nt` 是面向 Binance USDT-M 永續合約的量化研究與回測工具。v1 範圍限於資料整理、因子研究、策略回測與策略間資金再平衡，不提供實盤交易功能。

## 功能

- 使用 vn.py 4.5.0 與 vnpy_ctastrategy 1.4.1 作為 Python 策略介面。
- 預設從 Binance Vision 公開資料集下載 USDT-M K 線與 funding，並快取為 Parquet；保留 ClickHouse loader，但目前停用且不依賴 crypto-clickhouse。
- 以 Rust/PyO3 核心處理回測撮合、PnL、因子 IC／分層指標與多策略再平衡 replay；因子表達式沿用 vn.py AlphaDataset 的 Polars 實作。
- 提供 walk-forward 因子評估、線性 alpha pipeline、CTA／alpha 回測相容層，以及合成資料範例。

### 資料

`BinanceVisionLoader` 下載 USDT-M 1 分鐘 close-stamped K 線及 funding 結算，驗證可取得的 SHA-256 checksum，並以 symbol-month Parquet 快取已完成月份；當月 K 線由 daily 檔組成並每次重新抓取。`list_symbols()` 從 S3 listing 取得包含已下市標的 symbol 清單。`ClickHouseBarLoader` 保留供既有環境使用，但目前停用；此專案不依賴或連線 crypto-clickhouse。`clean_bars` 會正規化商品代號、檢查 UTC 時間格點、去除相同重複列、遮蔽不合理 OHLCV、補出中間缺口並標記只依賴過去資料的價格異常。典型流程是 `Vision → clean_bars → resample_close_stamped(incomplete="gap") → to_alpha_frame` 用於研究，或改接 `to_bar_data` 用於回測。研究 frame 保留 NaN 缺口列以維持時間序列連續；回測轉換略過 close 為 NaN 的列，`ffill` 合成列則照常轉成 bar。`CleanReport` 提供每商品去重、遮蔽、補缺口與異常值統計。`resample_close_stamped` 的 `min_coverage` 預設為 `1.0`；1 小時以下建議維持 `1.0`，日線研究可考慮 `0.95`（建議值而非硬規則）。達到門檻但含有缺分鐘的 bucket 仍可能是 `is_gap=True` 且價格有效，可用 `coverage` 判斷實際覆蓋率。

當月 funding 的 Vision 月檔尚未發布時，loader 預設會以 Binance REST 補取；雲端 IP 可能受地區限制，請設定 `VNPY_NT_BINANCE_PROXY`（例如透過自己的機器建立 SSH tunnel proxy）。

時間戳語意必須在合併前確認：funding rate 的 `08:00` 是結算時點；close-stamped K 線的 `08:00` 則是 `07:59–08:00` 這根 bar 的結束時間。兩者即使時間戳相同，也不代表觀測區間或事件語意相同。

#### 唯讀資料快照

`write_snapshot(cleaned, root, name, interval="1m", report=report)` 將清洗後資料與 SHA-256 manifest 寫入 `root/name`，並把 Parquet、manifest 與快照目錄設為唯讀；既有名稱不會覆寫。`read_snapshot(path)` 預設驗證檔案雜湊與列數。

#### PIT 流動性 universe

`pit_universe(bars, top_n=20, lookback=20, exit_rank=25)` 以嚴格過去的 rolling dollar volume 排名；資料不足時不入選，rebalance 之間維持既有成員，並以 `audit.attrs` 回報歷史標的與下市數。`min_history` 預設等於 `lookback`，且必須 `<= lookback`。`apply_universe` 可將 membership 套回 bars。

#### 前視擾動檢查

`perturbation_test(compute, frame, cutoffs)` 會將 cutoff 之後指定的 OHLC／VWAP 欄位乘上擾動因子，重算後比較 cutoff（含）以前的數值輸出；open-stamped `datetime=t` 的 bar 使用自己的 close 是允許的，因此 cutoff 使用 `<=`。

#### Dollar／volume bars

`dollar_bars` 與 `volume_bars` 可用固定 threshold（也可按 symbol 指定）或 `bars_per_day` 動態門檻從 1 分鐘資料建 bar；動態值只使用之前完整的 UTC 日資料。輸入 gap 會略過，未滿門檻的尾段丟棄。這是以分鐘 close 為邊界的近似，輸出時間不規則，適合單商品研究或 labeling，不可直接用於要求共同時間格點的截面 walk-forward。

#### 研究治理

`log_trial` 將實驗以 append-only CSV 記錄；設定 `VNPY_NT_TRIALS_LOG` 可啟用因子報告、walk-forward pipeline、CTA／Alpha 回測與 portfolio 的自動記錄。若由 `read_snapshot` 取得 `manifest.sha256`，可設定 `engine.data_hash = manifest.sha256`，或傳入 `PortfolioAllocator.run(..., data_hash=manifest.sha256)`，讓 trial 明確綁定資料版本；明確指定值優先於輸入 attrs。`lock_holdout` 會把最後一年封存成唯讀快照，`evaluate_holdout` 只允許評估一次；傳入的 context 僅供特徵 warmup，分數仍須限制在 holdout 日期。策略可依 `templates/HYPOTHESIS.md` 撰寫假說，經 `validate_hypothesis` 驗證為已 commit 且乾淨的檔案後，用 `engine.set_hypothesis(...)` 綁定；設定 `VNPY_NT_REQUIRE_HYPOTHESIS=1` 可要求回測必須提供假說。`FactorRegistry` 以原子 JSON 更新保存因子卡，並透過 `check` 記錄前視擾動結果；因子表達式變更後，舊檢查會標記為 stale。

啟用 `VNPY_NT_REQUIRE_HYPOTHESIS=1` 時，Portfolio 的每個 `Sleeve` 可用 `hypothesis="path/to/HYPOTHESIS.md"` 將已 commit 的假說傳給內部 CTA／Alpha engine；未設定的 sleeve 會拒絕回測。

### 回測與研究

- `vnpy_nt.cta.BacktestingEngine` 與 `vnpy_nt.alpha.BacktestingEngine` 保留 vn.py 策略回呼和資料物件，並以 `set_history(bars)` 接收記憶體 K 線。CTA `load_bar(k)` 可從完整輸入歷史讀取回測開始前的暖機 bars；請把起始日前資料也傳給 `set_history`，實際回測仍只使用 start/end 視窗。
- Alpha 只在對應 `(datetime, vt_symbol)` 有真實 bar 時成交，缺 bar 時掛單保留到下一根真實 bar。`delist_penalty` 預設為 `0`；下市時成本為 `|pos| × last_close × size × delist_penalty`，多空相同，`unsealed_last_bars` 以 `vt_symbol` 對應 holdout 封存前的真實最後 bar；課程 S8 使用 `0.1`。
- Alpha 回測的 `price_limit` 預設為 `None`，不套用 vnpy.alpha 的 A 股 ±10% 漲跌停；設定 `price_limit=0.1` 可明確重現原版限制。
- `vnpy_nt.research.WalkForwardSplitter` 支援 rolling／expanding 視窗、label purge 與 embargo。`factor_report` 回報每日 IC、RankIC、分層報酬和頂層換手；`LinearAlphaPipeline` 與 `LgbAlphaPipeline` 共用每折資料處理和 feature screen。LGB 的 `valid_len > 0` 會從 fold train 最後切出內部 valid，並在 inner train 與 valid 之間 purge `label_horizon + embargo` 個時間點；valid 只用於 early stopping，不會 refit。
- `LinearAlphaPipeline` 除 OLS／Ridge／Lasso 外，也可用 `equal`（`sign(mean RankIC)`）、`rank_ic`（`mean RankIC`）、`icir`（`mean RankIC / std(RankIC)`）或 `sharpe`（`mean(r) / std(r)`）合成因子；raw weights 會以絕對值總和歸一化。`weight_window` 限制每個 WF fold 內估權的最近訓練日期數，並在每個 fold step 重新估計。相關性去重時優先保留權重非零的因子，不納入所有因子皆為 NaN 的列。因子合成時 NaN 不參與當日排序，z 設為 0。Sharpe 的 `r` 是以 label 作為報酬計算的 rank-standardized factor return；若 label 本身是 rank，Sharpe 也就是對 rank 加權 label 計算。
- 若只對 PIT 池內標的排名，請保留日期列以維持時間序列連續，把池外列的所有因子與訓練標籤設成 NaN，並在輸出訊號中排除池外列。
- `vnpy_nt.portfolio.PortfolioAllocator` 先以 base capital 執行各 sleeve，再用固定、等權、inverse-volatility、risk-parity 或 HRP 權重於 Rust 中重播成交；scale 只使用 netting、成本與收盤 MTM 後的同一條 portfolio equity。支援日／週／月排程、drift 再平衡與同時間點成交淨額化。持倉商品缺少日線 open 時，再平衡數量會延至第一個有 open 的日期成交，並以 `deferred_rebalance_qty` 回報每日尚未執行的絕對數量總和；close 缺值沿用前收。

#### HRP（滾動）

`weight_method="hrp"` 採用 quant-pipeline-lite 同版的 HRP：群內與群間都按 `1/σ` 分配，使用平均連結、相關距離 `sqrt(0.5 × (1−ρ))` 與 `leaves_list` 順序；不採原版 `1/variance`，避免權重過度集中在低波動 sleeve。每次估權重只看 `returns[d-lookback:d]`，不含 d 日資料；權重於 d 日排程再平衡時生效，日／週／月 `schedule` 控制重估實際執行頻率。歷史不足、停用日期會排除；納入的 sleeve 至少需有 `min_periods` 筆有效觀測且在 d−1 日仍 active，其餘權重重新歸一化。日資料可先試 `lookback=180`（課程 S4-06 demo）。

`allocation_report` 記錄每個實際再平衡日的權重、風險貢獻與有效資產數；`cluster_risk_report` 可檢視樹狀群組風險，`compare_weight_methods` 對照毛／淨 Sharpe、年換手、年成本與 MDD，`rolling_sharpe` 檢查滾動表現。HRP 只有 2–3 個 sleeve 時通常接近 inverse-vol（兩個 sleeve 時恰為 `1/σ`），課程建議這類小組合用等權或 risk parity；不做 Sharpe 加權。HRP 仍可能集中，需監控風險貢獻；若相對等權的優勢小於額外換手成本，應採等權。

#### 組合風險控制

`PortfolioAllocator(..., risk=None)` 預設不啟用風險控制，也不新增輸出欄；傳入 `RiskOverlay()` 則啟用預設年化波動目標 0.20、lookback 60 日、min_obs 20、max_leverage 2、annualization 365、var_level 0.95 與 rebalance_band 0.1。`cvar_target`、`var_trigger_scale`、`drawdown_ladder` 與 `daily_loss_halt` 預設關閉。波動與 CVaR 目標使用截至 d−1 的 risk-off 組合報酬估計，於 d 日開盤調整；drawdown ladder、daily-loss halt 與 VaR trigger 則依 risk-on equity 狀態更新。

可選控制包括波動率目標（建議方法）、CVaR 目標、VaR breach 觸發降風險（僅損失日觸發），以及 drawdown ladder／單日損失 halt。`max_leverage` 限制 sleeve 層 exposure multiplier；實際 gross exposure 為該 multiplier 乘上各 sleeve 自身 gross。95% VaR 預期約每 20 日 breach 一次，2A trigger 會提高換手；60 日視窗估算 CVaR 的尾部約只有 3 個觀測，結果可能不穩；課程 S4 不建議將 drawdown de-risk 設為預設。

### 事後成本疊加

`funding_cashflows` 以結算時點前的 signed position 計算 funding 現金流；`impact_costs` 以成交 bar 的 quote volume 估算市場衝擊，`sizes` 必填，支援 scalar 或以正規化 symbol 為 key 的 multiplier 字典。兩者都可接受 close-stamped DataFrame 或 vn.py `BarData` 列表。`apply_costs` 將每日 funding 加到 `net_pnl`、impact 從 `net_pnl` 扣除，支援 CTA pandas 與 Alpha polars daily frame；`cost_sensitivity` 固定 funding 與下市成本，只調整 commission、slippage 與 impact 倍數。`PortfolioAllocator` 的 `funding`、`impact_coef` 與 `impact_exponent` 會在每個 sleeve 層套用 overlay，再進行線性 replay。

成交價處理上，vn.py 原版不量化成交價；本專案僅在 `pricetick > 0` 時用 Nautilus `Price` 對成交價 tick 量化，`pricetick <= 0` 則保留原值。這是唯一的成交價語意差異；若成交價已對齊 tick，兩者結果相同。tick／lot 精度超過 9 位會回傳 `ValueError`，不觸發 Rust panic。相關係數去重時，NaN 以當日中位名次處理，標準化後輸出 0。

CTA parity benchmark 以固定 seed、20,000 根合成分鐘線測量 `run_backtesting` 加 `calculate_result`，各策略跑 3 次取中位數，不含統計報告：

| 策略 | vn.py 原版 | Rust per-order | scalar BAR／bool batch | batch／per-order |
| --- | ---: | ---: | ---: | ---: |
| AtrRsi | 0.398 s | 0.494 s | 0.550 s | 1.113x |
| BollChannel | 0.079 s | 0.107 s | 0.127 s | 1.187x |
| DoubleMa | 0.422 s | 0.514 s | 0.471 s | 0.916x |
| TurtleSignal | 1.017 s | 1.054 s | 1.041 s | 0.988x |

四策略各自取 3 次中位數後，整體中位數為 per-order 0.504 s、batch 0.511 s；`batch/per-order` 四策略比值的中位數為 1.051x。因此統一保留 per-order Rust 撮合，不按策略混用。對照測試中的 batch 版本使用 `Vec<bool>` side、BAR scalar OHLC，TICK 保留逐單價格。Parity 測試會輸出 batch 版本較慢策略的 cProfile cumulative 前 15 名；撮合語意與結果 parity 有測試覆蓋。

## 風險與限制

此專案僅供研究和歷史回測，不會連線下單。組合配置假設 sleeve 內部 sizing 不會依分配資本改變，並以線性縮放成交量；v1 不做組合層 lot 取整。線性研究與因子報告要求每個 symbol 在其首末觀測時間之間都有列；中間時間點缺列或 `(datetime, vt_symbol)` 重複會報錯，請補齊 bar（例如補 NaN 列）或移除該 symbol。回測結果不代表未來績效。vn.py 4.5.0 沒有 `Exchange.BINANCE`，因此目前使用 `Exchange.GLOBAL`。

## 安裝與測試

需要 Python 3.12、Rust 1.100+ 與 maturin；安裝會編譯依賴 `nautilus-model 0.69.0` 的 PyO3 擴充：

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e '.[dev]'
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest
```

Alpha 模型額外依賴 polars、pyarrow、scikit-learn、scipy 與 lightgbm（`LgbAlphaPipeline`）；不安裝 torch。若要執行唯讀 ClickHouse 整合測試，設定 `CH_TEST_HOST`（以及可選的 `CH_TEST_PORT`、`CH_TEST_USER`、`CH_TEST_PASSWORD`、`CH_TEST_DATABASE`、`CH_TEST_SYMBOL`、`CH_TEST_T0`、`CH_TEST_T1`）；未設定 host 時會略過。

## 範例

範例預設使用可重現合成資料：

```bash
.venv/bin/python -m examples.cta_backtest
.venv/bin/python -m examples.alpha_research
.venv/bin/python -m examples.multi_strategy
PYTHONPATH=. .venv/bin/python examples/clean_data.py
PYTHONPATH=. .venv/bin/python examples/afml_station1.py
PYTHONPATH=. .venv/bin/python examples/research_governance.py
PYTHONPATH=. .venv/bin/python examples/backtest_costs.py
PYTHONPATH=. .venv/bin/python examples/vision_download.py --symbols BTCUSDT --month 2024-01
```

若要在 CTA 範例使用 ClickHouse，需先設定 `CH_HOST`、`CH_PORT`、`CH_USER`、`CH_PASSWORD`、`CH_DATABASE`、`CH_T0`、`CH_T1` 環境變數，再加上 `--clickhouse`。
