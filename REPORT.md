# 完整流程報告：Binance USDT-M 截面 alpha 研究到回測

本報告記錄用 `vnpy-nt` 對真實 Binance Vision 資料，從資料下載一路跑到封存 holdout 的一次完整流程。腳本在 [`e2e/`](e2e/)，所有數字都來自 [`e2e/results/`](e2e/results/) 的輸出檔，原始 log 在 [`e2e/logs/`](e2e/logs/)，每次實驗都記在 [`e2e/trials_log.csv`](e2e/trials_log.csv)。

**結論**：LGB 的截面排序能力在 holdout 仍然存在（h1 RankIC 研究段 0.098、holdout 0.084），但策略扣掉 funding 和市場衝擊後在研究段和 holdout 都虧損。依 [`XS-001`](e2e/hypotheses/XS-001.md) 事先寫好的退役條件（2× 成本下 Sharpe < 0、最大回撤 > 25%），這個策略判定失敗。

## 1. 設定

| 項目 | 設定 |
|---|---|
| 市場 | Binance USDT-M 永續合約，2023-01 到 2026-11 |
| 資料 | Binance Vision 1m K 線＋funding 月檔，清洗後重採樣成 1d（`min_coverage=0.95`）與 1h |
| universe | PIT 流動性 universe：過去 30 天 dollar volume top 50，每 7 天更新，排名掉到 70 名外才剔除，`min_history=30` |
| holdout | 最後 365 天（2025-12-01 到 2026-12-01），用 SHA256 鎖定，只評估一次 |
| 研究段 | holdout 之前；WF OOS 期間 2024-01-05 到 2025-11-24 |
| 特徵 | vn.py Alpha158 加上 4 個自訂因子（`mom_20`、`rev_5`、`vol_20`、`vwap_dev`） |
| WF | rolling，訓練 365 天、測試 30 天、step 30，label horizon 3，purge 加 embargo 1 天，共 23 個 fold |
| 模型 | Linear（Ridge α=10，相關性 > 0.7 去重，IC screen 門檻 0.005）；LightGBM（label 先做截面 rank，內部 valid 60 天也做 purge/embargo） |
| Alpha 策略 | 每 3 天依 signal 做多前 10、空後 10，等名目金額，總曝險 1×，本金 100 萬 USDT |
| CTA 策略 | BTCUSDT 1d 雙均線（10/20） |
| 組合 | CTA 和 Alpha 兩個 sleeve 用 risk parity，每月再平衡 |
| 成本 | 手續費 5 bp；funding 依實際結算時點的持倉計算現金流；市場衝擊用 sqrt 模型（係數 0.03，依成交佔該根 bar quote volume 的比例）；另做手續費＋衝擊 1×／2×／3× 敏感度（funding 不乘倍數） |
| 治理 | 回測前檢查 HYPOTHESIS（[`XS-001`](e2e/hypotheses/XS-001.md)、[`CTA-001`](e2e/hypotheses/CTA-001.md)）；因子登錄進 registry 並做前視擾動檢查；每次實驗自動寫進 trials_log |

## 2. 資料

| 項目 | 數值 |
|---|---|
| symbol | 935 個 USDT-M symbol 出現在 Vision listing，924 個在期間內有資料 |
| 1d／1h／funding | 609,534／14,620,338／2,632,481 列 |
| snapshot SHA256 | 1d `9f5b6008…40dc9`、1h `3a5e2384…f2f3aae`、funding `e3a0e872…b0e5` |
| holdout SHA256 | `a83a47dc…cc35`（[lock 檔](e2e/holdout/)） |
| 下市後的平 bar | Vision 在合約停止交易後會留下價格不變、成交量 0 的 K 線，共 23,771 根、分布在 86 個 symbol，全部遮成缺口 |
| PIT universe | 612 個 symbol 進入過排名、234 個當過成員，其中 14 個已下市；平均每天 48.4 個成員 |

## 3. 因子（研究段，h1）

4 個自訂因子都通過前視擾動檢查：把 cutoff 之後的 close／vwap 乘以 10，cutoff 之前的因子值完全不變。

| 因子 | 公式 | RankIC | RankICIR | 分層多空日均 |
|---|---|---|---|---|
| mom_20 | `close / ts_delay(close, 20) - 1` | −0.0157 | −0.065 | 0.00298 |
| rev_5 | `-(close / ts_delay(close, 5) - 1)` | 0.0395 | 0.170 | −0.00111 |
| vol_20 | `ts_std(close / ts_delay(close, 1) - 1, 20)` | −0.0915 | −0.293 | −0.00069 |
| vwap_dev | `close / vwap - 1` | −0.0204 | −0.086 | 0.00102 |

依需求只看 IC 和分層，不做因子顯著性檢定。分層報酬固定用下一期（1 期）報酬計算，所以 h1、h3 的分層數字相同；IC 則依各自的 horizon 計算。

## 4. 模型（WF OOS）

| 模型 | h1 RankIC | h1 ICIR | h1 正比例 | h3 RankIC | h3 ICIR |
|---|---|---|---|---|---|
| Linear | 0.0116 | 0.058 | 53.6% | 0.0151 | 0.078 |
| LightGBM | **0.0983** | **0.405** | 65.7% | 0.1151 | 0.485 |
| LightGBM（holdout） | 0.0845 | 0.360 | 62.4% | 0.1181 | 0.524 |

選 LightGBM 進回測。holdout 的 RankIC 和研究段差不多，排序能力沒有在樣本外消失。

## 5. 回測

| | 研究段（696 天） | holdout（365 天） |
|---|---|---|
| Alpha 扣成本前 | −37.6% | +29.1%，Sharpe 0.77 |
| Alpha 扣手續費後 | −48.4% | +24.3%，Sharpe 0.69 |
| Alpha 再扣 funding 與衝擊 | **−116.4%**（權益變成負數） | **−26.0%**，最大回撤 −63.7% |
| funding／衝擊／手續費 | −566,788／112,926／107,788 | −429,951／73,624／47,520 |
| 成交筆數／年化週轉 | 6,652／113× | 3,156／95× |
| 成本 1×／2×／3× | −116.4%／−138.5%／−160.5% | −26.0%／−38.1%／−50.2% |
| 2× 成本 Sharpe | −1.15 | −0.71 |
| CTA（BTC 10/20） | +2.6%，Sharpe 0.39，最大回撤 −5.8%，67 筆 | +2.7%，Sharpe 0.90，最大回撤 −2.5%，31 筆 |
| 組合（risk parity，每月） | −8.6%，Sharpe −0.60，最大回撤 −16.5%，32 次再平衡 | −3.0%，Sharpe −0.29，最大回撤 −10.8%，14 次再平衡 |

金額單位是 USDT，本金 100 萬。報酬和最大回撤以小數表示；`cost_sensitivity` 的 JSON 裡 `max_drawdown` 沿用 vn.py 的百分比單位（例如 −63.68 代表 −63.68%）。研究段扣完所有成本後權益最低到 −283,449，從那之後年化報酬、波動和 Sharpe 都沒有意義，只看總報酬就好。

### 虧損來源

研究段的 funding 幾乎都來自單一事件：2025 年 8–9 月 MYXUSDT 軋空，價格從約 0.1 漲到約 15，funding 改成每小時結算且長時間在 −2%。光這一檔，空單就付了約 436,638 USDT（[`diag_alpha.json`](e2e/results/diag_alpha.json)）。funding 數字已經和 Vision 原始檔對過。依方向分，空單付了 −498,898、多單付了 −67,890。

推測原因是 LGB 偏好去空高波動、funding 很負的幣。改法可以是排除 funding 極端的空單，或改用扣掉 funding 的 label。holdout 沒有拆每個 symbol 的明細，因為那需要重跑 holdout，而 holdout 只能評估一次。

## 6. 判定

依 [`XS-001`](e2e/hypotheses/XS-001.md) 事先寫好的退役條件：
- 2× 成本下 Sharpe < 0：研究段 −1.15、holdout −0.71，**觸發**。
- 最大回撤 > 25%：holdout −63.7%，**觸發**。
- OOS RankIC 連續 3 個月 ≤ 0：未觸發。

**XS-001 判定失敗**。CTA-001 在研究段和 holdout 都是正報酬，但交易筆數少（67／31 筆），只能算一個示範用的 sleeve。

## 7. 跑完後修掉的問題

這次 e2e 在 vnpy-nt 合併 #10 之前執行。當時有兩件事是在 e2e 腳本裡處理的：
- **下市後的平 bar**：改成缺口（`mark_dead_bars`）。
- **成交在缺 bar 的日期**：vn.py 會拿前一天的價格成交下市前送出的單，這種成交當天沒有 bar，衝擊改用最後一個有成交的日期估算（`impact_with_stale_fills`）。研究段影響 1 筆、holdout 影響 2 筆。

跑完後在 vnpy-nt 修了 3 個核心問題，已合併：
- **Alpha 下市**：只在真實 bar 上成交；最後一根有資料的 bar 就是下市時間點，可設定罰持倉價值的比例（`delist_penalty`），多空都扣。
- **CTA warmup**：`load_bar(n)` 可以讀到 start 之前的暖機資料。
- **PIT universe**：`min_history > lookback` 直接報錯。

第 1–6 節的數字全部是當時那一次的結果（腳本版本見 commit `ff5255f`）。

### 重跑驗證（流程可重現性，不是新的樣本外證據）

holdout 期間第一次已經評估過，下面兩次重跑都只用來確認流程跑得通、修正前後差多少，不能當成新的 holdout 證據。兩次都在全新環境從頭安裝，沿用已下載的 Vision 快取，重新做清洗、重採樣、snapshot、研究、回測與 holdout。結果在 [`e2e/rerun/`](e2e/rerun/)。

- **A**：vnpy-nt main（含 #10），原本的 e2e 腳本，`delist_penalty=0`。
- **B**：A 再加 vnpy-nt PR #11（`cost_sensitivity` 計入下市成本），e2e 設 `delist_penalty=0.1`，並用完整資料的最後一根真實 bar 當 `unsealed_last_bars`，避免把 holdout 截斷誤判成下市。

兩次的 snapshot、holdout SHA256、universe、因子與 Linear／LGB 的 RankIC 都跟第一次完全一樣。

| | 第一次 | A | B |
|---|---|---|---|
| 成交在缺 bar 日期的筆數（研究段／holdout） | 1／2 | 0／0 | 0／0 |
| 下市罰款（研究段／holdout） | — | — | 13,695（BNX、BAKE、HIFI）／9,081（DEGO、TON） |
| 研究段 Alpha 扣完成本 | −116.39% | −116.40% | −116.65% |
| holdout Alpha 扣完成本 | −26.01% | −25.99% | −27.01% |
| holdout 2× 成本 Sharpe | −0.713 | −0.712 | −0.733 |
| holdout 組合 | −2.99% | −2.99% | −3.00% |

XS-001 的判定不變。目前 `e2e/` 的腳本是 B 的版本，已通過 ruff。

### 組合方法與 vol target 比較（研究段，vnpy-nt `233d9b4`）

用 vnpy-nt main `233d9b4`（含 #12 `RiskOverlay`、#13 HRP）跑 [`e2e/04_allocation.py`](e2e/04_allocation.py)，比較四種 sleeve 權重，各跑「不加風控」和「`RiskOverlay()` 預設 vol target 20%」兩種。資料、snapshot、OOS signal 都沿用上面 B 那次重跑。

- **期間**：只用研究段 2024-01-05 → 2025-12-01，沒有讀 holdout。holdout 已經評估過，不拿來挑方法。
- **共同設定**：sleeve 是 CTA BTC 和 XS alpha；`lookback=60`、每月再平衡、`drift_threshold=0.1`，成本含 fee、funding、impact、下市罰 10%。
- **重現檢查**：不加風控的 risk parity 總報酬 −8.67%，跟 B 的研究段組合完全一樣。

| 風控 | 方法 | 毛 Sharpe | 淨 Sharpe | 年化波動 | MDD | 總報酬 | 年換手 | 年成本 |
|---|---|---|---|---|---|---|---|---|
| 無 | equal | −0.66 | −0.88 | 29.0% | −53.6% | −43.7% | 58.3× | 6.2% |
| 無 | inverse_vol | −0.19 | −0.45 | 7.4% | −14.8% | −6.7% | 20.0× | 1.9% |
| 無 | risk_parity | −0.38 | −0.61 | 7.3% | −16.6% | −8.7% | 17.5× | 1.7% |
| 無 | hrp | −0.19 | −0.45 | 7.4% | −14.8% | −6.7% | 20.0× | 1.9% |
| vol 20% | equal | 0.03 | −0.30 | 24.8% | −35.3% | −18.2% | 77.6× | 8.0% |
| vol 20% | inverse_vol | −0.35 | −0.62 | 13.7% | −27.2% | −16.4% | 37.2× | 3.6% |
| vol 20% | risk_parity | −0.56 | −0.79 | 13.6% | −30.4% | −20.0% | 32.4× | 3.1% |
| vol 20% | hrp | −0.35 | −0.62 | 13.7% | −27.2% | −16.4% | 37.2× | 3.6% |

- **HRP 等於 inverse_vol**：只有兩個 sleeve 時，HRP 只有一次二分，兩邊各一個 sleeve，所以權重就是 1/σ。每個再平衡日兩者權重最大差 4.4e-16。
- **vol target 讓 1/σ 類方法變差**：
  - 組合本身年化波動只有約 7%，離 20% 目標很遠，倍數大多頂到上限 2（平均 1.92）。
  - 這等於把虧錢的組合加槓桿，MDD 和虧損都變大。
- **等權加 vol target 有改善**：等權時風險大多來自 alpha sleeve，組合波動 29%，高於目標，所以高波動期間倍數會降到 1 以下（平均 1.26，1/σ 類方法是 1.92）。淨 Sharpe 從 −0.88 升到 −0.30，MDD 從 −53.6% 降到 −35.3%，但仍然是負的。
- **結論**：四種方法、加不加 vol target，研究段淨 Sharpe 都是負的。XS-001 的判定不變。課程建議只有兩、三條策略時用等權或 risk parity，這組資料也看不出 HRP 有額外好處。

`allocation_report`（HRP 每次再平衡的權重與風險占比）、比較表和 trials_log 新增的 10 筆在 [`e2e/rerun/allocation_233d9b4/`](e2e/rerun/allocation_233d9b4/)。

### 線性因子合成比較（研究段，vnpy-nt main `704184a`）

用 [`e2e/05_combine.py`](e2e/05_combine.py) 比較 `LinearAlphaPipeline` 的 ridge（原本的 Linear）和 4 種因子合成。WF 切法、screen（`corr_threshold=0.7`、`ic_min=0.005`）、PIT universe、snapshot 都跟 B 那次重跑一樣，每組都用 XS 多空各 10 檔回測，扣 fee、funding、impact 和下市罰 10%。

- **期間**：OOS 是 2024-01-05 → 2025-11-24，共 23 個 fold。只用研究段，沒有讀 holdout。
- **權重怎麼估**：每個 fold 都用訓練段估。整段是 365 天，`_w90` 只用最近 90 天。
- **非成員排除**：非 universe 成員的因子和 label 都設成 NaN，不參與當日排序，也不參與因子篩選（#16 起，全部因子缺值的列不納入篩選）。

| 方法 | RankIC h1 | ICIR h1 | 毛報酬 | 淨報酬 | 淨 Sharpe | 2× 成本 Sharpe | MDD | funding | 年換手 |
|---|---|---|---|---|---|---|---|---|---|
| ridge | 0.012 | 0.06 | −63.1% | −113.3% | −1.55 | −1.87 | −116.3% | −262,579 | 123× |
| equal | 0.094 | 0.39 | −57.6% | −111.7% | −1.24 | −1.45 | −112.9% | −303,434 | 99× |
| rank_ic | 0.103 | 0.37 | −64.0% | −110.0% | −1.27 | −1.44 | −112.4% | −265,047 | 82× |
| icir | 0.100 | 0.38 | −64.0% | −110.6% | −1.30 | −1.49 | −112.8% | −259,742 | 86× |
| sharpe | −0.006 | −0.02 | −4.4% | −17.3% | −0.36 | −0.71 | −48.0% | +55,479 | 93× |
| rank_ic_w90 | 0.094 | 0.35 | −48.6% | −77.0% | −0.92 | −1.10 | −87.5% | −83,272 | 82× |
| icir_w90 | 0.090 | 0.35 | −43.4% | −75.5% | −0.85 | −1.04 | −87.1% | −95,598 | 92× |
| sharpe_w90 | −0.012 | −0.05 | −9.1% | −22.9% | −0.44 | −0.83 | −36.1% | +77,242 | 106× |

- **單位**：淨報酬、淨 Sharpe、MDD 都是 1× 成本，以本金 100 萬計算，MDD 低於 −100% 代表權益變成負數。funding 是 USDT，負數是付出。
- **參考**：02 選用的 LGB，RankIC 0.098、ICIR 0.41，研究段淨報酬 −116.65%。

觀察：
- **用 IC 加權，RankIC 跟 LGB 差不多**：OOS RankIC 從 ridge 的 0.012 升到 0.09–0.10，但用整段估權重的 equal／rank_ic／icir 扣完成本後，跟 ridge 一樣虧掉超過本金。RankIC 看的是全體的排序，回測只做頭尾各 10 檔，損益主要來自極端報酬和 funding，funding 付了 26–30 萬。
- **sharpe 加權的 RankIC 接近 0，但虧最少**：毛報酬 −4.4%，funding 是收到 5.5 萬，淨報酬 −17.3%。它用 label 的報酬大小加權，會偏重尾部報酬，跟 rank_ic 的權重有 37% 的（因子, fold）正負號相反。
- **最近 90 天估權重**：rank_ic 和 icir 改成 90 天後，funding 降到 8–10 萬，淨報酬從約 −110% 改善到約 −76%；sharpe 則從 −17.3% 變差成 −22.9%。
- **結論**：8 組扣完成本全部是負的，2× 成本 Sharpe 也全部小於 0，XS-001 的判定不變。這 8 組是在同一段研究 OOS 上比出來的，屬於多重測試，不能當成選方法的證據；holdout 已經評估過，也不能拿來確認。trials_log 新增 32 筆。

比較表、每個 fold 的因子權重、log 和新增的 trials_log 在 [`e2e/rerun/combine_704184a/`](e2e/rerun/combine_704184a/)。

## 8. 範圍

本版只做研究到回測。沒有做實盤、模擬盤、CPCV、DSR／PBO。
