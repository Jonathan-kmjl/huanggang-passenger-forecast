# 基於香港政府開放數據的跨境口岸客流預測與風險感知決策支援系統
# Huanggang / Lok Ma Chau Cross-Border Passenger Forecasting & Live Decision System

本方案整合口岸歷史流量、天文台天氣與熱帶氣旋信號、金管局匯率、雙曆法節假日及鄰近口岸跨站分流等多源數據，建立一套面向跨境交通營運的**客流量預測與決策支援系統**，提供未來 1 至 3 日客流預測及預測區間估計，支援前線人力安排、跨境運力調度及高峰期應變決策。除預測準確度外，系統亦針對模型可解釋性、結構性變化（Regime Shift）及生產環境可靠性進行評估。

A **risk-aware, leakage-safe end-to-end ML forecasting system** for cross-border passenger volume at Hong Kong's Huanggang (Lok Ma Chau) control point. It integrates multi-source official Hong Kong open data (ImmD traffic, HKO weather & cyclone warnings, HKMA FX, sister-port spillover, and HK/Mainland holiday calendars) into a **Direct Multi-Horizon forecasting pipeline** with **Split Conformal prediction intervals (80% / 90%)**, **out-of-sample explainability & stress testing**, **transparent cold-start failure analysis**, **FastAPI serving**, and an **interactive decision dashboard**.

- **技術棧 / Tech Stack**: `Python 3.11` · `LightGBM` · `XGBoost` · `scikit-learn` · `SHAP` · `FastAPI` · `GitHub Actions` · `unittest`
- **補充報告 / Detailed Reports**: [EVALUATION.md](EVALUATION.md) · [BENCHMARK.md](BENCHMARK.md) · [EXPLAINABILITY.md](EXPLAINABILITY.md) · [DATASETS.md](DATASETS.md)
- **語言切換 / Language**: [繁體中文](#繁體中文) · [English](#english)

---

## 繁體中文

### 管理層摘要（Executive Summary）

> **給招聘經理與技術主管的 30 秒概覽** — 以下為本決策支援平台的關鍵營運價值與驗證成果；完整技術細節、基準數據與壓力測試見第 1 至第 8 節。

| 評估維度 | 核心成果與工程亮點 |
| --- | --- |
| **業務痛點與定位** | 皇崗口岸為深港唯一 24 小時陸路口岸，承接福田（22:30 關閉）及羅湖（24:00 關閉）的深夜分流；2026 年 10 月新聯檢大樓啟用後日均客流急升 **2.47 倍**至 10.7 萬人次。平台旨在支援**前線人力排班、穿梭巴士運力調度及高峰期風險管理**。 |
| **營運準確度與商業價值** | 於最近 28 天獨立驗證期間，次日預測（`h=1`）平均誤差維持於 **4.76%（入境）** 及 **4.26%（出境）**；相比傳統「星期同比基準（`lag_7`）」的 6.92%–6.98%，**每日額外減少約 1,210 至 1,530 名旅客的估算誤差**（`MASE 0.61–0.69`）。全體 6 個陸路口岸 `h=1` 合計誤差為 **3.66%（入境）** / **3.23%（出境）**。 |
| **風險管理與不確定性** | 採用**分割式共形預測（Split Conformal Prediction）**輸出經校準的 **80% / 90% 預測區間**（次日實測覆蓋率達 **82.1%–85.7%** / **92.9%–96.4%**），讓營運團隊可按點預測編排常態班次，並以 90% 上界規劃高峰備援資源。 |
| **架構嚴謹度與可解釋性** | 採用直接多期（Direct `h=1,2,3`）**LightGBM**，嚴格平移所有滯後特徵以杜絕未來資訊洩漏（附 7 項 `unittest` 自動化驗證），並結合 **樣本外 SHAP**、**置換重要性（ΔWMAPE）**與**風球／假期情境壓力測試**確保決策邏輯符合業務常識。 |
| **系統部署與誠實治理** | 已建立 **FastAPI 服務**、**單頁式實時決策儀表板**及 **GitHub Actions 每 15 分鐘輪候快照排程**；同時誠實量化新大樓啟用首週的冷啟動低估（約 39%–43%），作為後續漂移監控與冷啟動保護機制的設計依據。 |

---

### 1. 業務背景與營運目標

皇崗口岸（香港入境事務處每日統計稱為「落馬洲管制站」）是深港之間唯一 24 小時通關的陸路口岸。由於福田口岸（落馬洲支線）於 22:30 關閉、羅湖口岸於午夜 24:00 關閉，深夜過境人流會自然分流並集中至皇崗，令該口岸的人力排班與穿梭巴士調度對夜間及跨口岸波動尤為敏感。

2026 年 10 月 12 日，重建後的皇崗聯檢大樓正式啟用並實施「合作查驗、一次放行」。在入境處的公開每日數據中，該口岸名稱於當日起由 `Lok Ma Chau` 過渡至 `Huanggang`（10 月 12 日當日同時出現兩筆紀錄），日均總客流量亦由 9 月的 **43,523 人次**顯著躍升約 2.47 倍至 **107,343 人次**（10 月 12 日至 12 月 8 日平均）。

本系統為跨境交通管理及口岸營運團隊提供一套**數據驅動、可審計且嚴格防範未來資訊洩漏（Leakage-Safe）**的決策支援方案：
1. **未來 1–3 日客流與不確定性預測**：同時輸出點預測及經校準的 80% 與 90% 預測區間，並嚴格對比「上星期同日（Seasonal Naive `lag_7`）」傳統營運基準，協助管理層平衡常態排班與高峰備援資源配置。
2. **實時過關輪候監測與時段建議**：透過定時採集入境處每 15 分鐘輪候狀態，提供即時口岸擁擠度看板與未來 24 小時過關時段建議。
3. **結構性變化下的模型治理**：明確量化新大樓啟用首週的冷啟動系統性偏差，為漂移監控與後續重訓機制提供實證依據。

*(以下所有評估數據均來自 2026 年 12 月 10 日重跑結果；所有模型均嚴格按時間順序切分訓練與驗證視窗，確保無任何時序打亂或未來特徵洩漏。)*

---

### 2. 系統架構與專案模組

本系統涵蓋由多源數據整合、特徵工程、模型訓練與區間校準、多模型基準對照、樣本外可解釋性驗證至 API 設計及部署的完整生命週期：

```text
├── .github/workflows/
│   └── collect_queue.yml      # GitHub Actions 每 15 分鐘自動採集實時輪候快照
├── colab/
│   └── zero_shot_baseline.py  # Colab 零樣本基準對照（Chronos-Bolt-Small / TimesFM / Prophet）
├── dashboard/
│   └── index.html             # 單頁式互動決策儀表板（實時狀態、最佳過關時段、3 日預測區間圖）
├── src/
│   ├── etl.py                 # 整合入境處、運輸署、天文台、金管局及統計處開放數據
│   ├── ports.py               # 口岸映射、營運時段屬性與特徵定義（54 項日特徵 / 19 項輪候特徵）
│   ├── features.py            # 時序滯後（Lag）、跨口岸份額、雙曆法假期、天氣與結構斷點特徵
│   ├── collect_weather.py     # 擷取及快取天文台 9 日天氣預報（供生產環境離線推理使用）
│   ├── collect_fx.py          # 擷取金管局每日人民幣兌港元匯率
│   ├── collect_queue.py       # 採集入境處每 15 分鐘居民／訪客輪候狀態至 CSV / SQLite
│   ├── train_daily.py         # 訓練直接多期 LightGBM（h=1,2,3）、Ridge、分位數模型及 SHAP 圖
│   ├── train_queue.py         # 輪候擁擠度分類器訓練管線（待累積滿 200 筆快照後啟用）
│   ├── forecast.py            # 多期推理與分割式共形預測（Split Conformal）區間校準
│   ├── evaluate.py            # 四維度評估（營運 / ML / 覆蓋率 / 基準對比）及冷啟動壓力測試
│   ├── benchmark.py           # 6 組模型同切分點公平對照基準測試
│   ├── explain.py             # 樣本外全局 SHAP、置換重要性（ΔWMAPE）與領域敏感度壓力測試
│   ├── retail_lag.py          # 港人北上出境人次與本港零售銷貨額滯後相關性旁證分析
│   └── api.py                 # FastAPI 服務端點與模型健康狀態檢查
└── tests/
    └── test_pipeline.py       # 7 項單元測試（防洩漏驗證、假期邏輯、API 契約及區間單調性測試）
```

---

### 3. 多源數據整合策略

數據管線完全採用**香港特區政府官方開放數據**（`DATA.GOV.HK` 及各部門 API）。深圳官方開放數據平台因須註冊 `appKey` 授權，故本儲存庫未有收錄。

| 數據來源 | 專案用途 | 本地檔案路徑 |
| --- | --- | --- |
| **入境事務處每日旅客人次** | **預測目標**。按管制站、出入境方向及旅客類別（香港居民、內地訪客、其他訪客）劃分，涵蓋 2021-01-01 至 2026-12-08（共 64,126 筆）。 | `data/raw/immd_daily_passenger_traffic_eng.csv` |
| **入境事務處每 15 分鐘輪候 JSON** | **實時擁擠度狀態**（正常／繁忙／非常繁忙）。因官方未提供歷史存檔，現透過 GitHub Actions 定時累積快照。 | `CPQueueTimeR.json`、`CPQueueTimeV.json` |
| **運輸署月報表 8.1(c)、8.2、8.3** | 落馬洲過境車輛及皇崗穿梭巴士月度數據。表 8.2 僅作數據一致性核對（截至 2026 年 9 月，皇崗月總和與每日檔差異低於 0.08%），不納入特徵。 | `data/raw/td_table81c_*.csv`、`td_table82_*.csv`、`td_table83_*.csv` |
| **香港天文台開放數據** | 上水站每日氣溫、天文台總部雨量、熱帶氣旋警告信號，以及供生產推理讀取的 9 日天氣預報快取。 | `data/raw/hko_temp/`、`hko_rain/`、`hko_tc_warning_signals.dat`、`hko_9day_forecast.json` |
| **香港金融管理局（HKMA）** | 每日人民幣兌港元匯率，加入至少 1 日滯後以確保無未來資訊洩漏（目前序列至 2026-11-30）。 | `data/raw/hkma_fx_daily.json` |
| **政府統計處表 620-67001** | 本港零售業總銷貨價值，僅作「港人北上與本地消費」宏觀旁證研究，不作為預測特徵。 | `data/raw/censtatd_table_620-67001_retail_sales.json` |

**納入建模的 6 個深港陸路口岸**：皇崗（落馬洲）、福田（落馬洲支線）、羅湖、深圳灣、香園圍（蓮塘）、文錦渡。沙頭角於統計檔內全為 0，機場、高鐵西九龍站及港珠澳大橋屬不同交通走廊，均不計入陸路口岸總和。訓練起始日設於 **2023-02-06（全面免檢疫通關）**，避免疫情期間長期歸零的紀錄拉低基準水平（滯後特徵仍可追溯更早日期）。

---

### 4. 核心工程設計與建模演進

專案早期曾嘗試以「單步預測 + 遞迴推算未來 7 日」的架構及「總客流 × 口岸佔比」拆解法，惟實證測試顯示遞迴路徑於 7 日預測表現遜於上星期同日基準，而佔比法在面對口岸結構性變化時亦會產生顯著偏差。現行架構針對上述瓶頸作出系統性重構：

1. **跨改名序列無縫整合**：將 `Lok Ma Chau` 與 `Huanggang` 統一映射至 `port_id=huanggang`，並將 2026-10-12 重疊當日的兩筆人次加總，確保長期序列連續一致。
2. **直接多期預測（Direct Multi-Horizon）取代遞迴**：針對未來 $h=1, 2, 3$ 日分別建立獨立模型。所有自身滯後、鄰港口岸流量、居民出入境比例、天氣及匯率特徵均嚴格平移至少 $h$ 日；單元測試會驗證改動當日目標值絕不會影響當日輸入特徵。
3. **對數殘差目標函數**：模型預測 `log1p(total) - log1p(lag_7)`（相對上週同日的對數殘差），採用 L1 損失函數並以時序尾段作為 Early Stopping 驗證，使模型專注捕捉週期波動以外的邊際變化。
4. **結構性變化特徵與樣本加權**：引入 `is_new_huanggang`、`days_since_new_port_open`、`clearance_mode` 及 `is_huanggang_freight_ended`（貨運於 2025-12-21 結束），並將 2026-10-12 新大樓啟用後的樣本權重設為 **3.0**，協助模型更快收斂至新常態水平。
5. **54 項跨口岸與雙曆法特徵工程**：整合鄰港口岸滯後與份額、香港與內地分開標註的公眾假期／假期前夕／黃金週／長週末起訖旗標、上水氣溫與雨量、熱帶氣旋信號及滯後匯率。
6. **離線天氣快取與訓練推理一致性**：訓練階段使用歷史實測天氣；生產環境推理則讀取預先擷取的 `hko_9day_forecast.json`，避免重複昨日天氣，亦不依賴 API 請求時的即時外部連線。
7. **分割式共形預測（Split Conformal Prediction）與區間單調性**：先在校正集之前擬合 10/90 與 5/95 分位數模型，再於獨立的 28 日校正尾段計算非一致性邊際（Nonconformity Margin），並強制約束 90% 區間必須完全包含 80% 區間，為風險管理提供可靠邊界。
8. **決策可解釋性輸出（SHAP）**：`train_daily.py` 會自動生成出入境的 SHAP Waterfall 圖表（`artifacts/shap_waterfall_Arrival.png`、`artifacts/shap_waterfall_Departure.png`），供技術主管與營運人員審視單日預測的關鍵驅動因子。

---

### 5. 評估結果與實證發現

以下評估於最近 28 天未參與訓練的獨立驗證資料上進行（訓練集嚴格截止於 2026-11-11 之前）。技術指標定義：**WMAPE** 為按客流量加權的絕對百分比誤差；**MASE < 1** 代表平均絕對誤差（MAE）優於「上星期同日」基準；**覆蓋率**為實際客流落入預測區間的天數比例。

#### 5.1 皇崗口岸直接多期表現（LightGBM vs. 上星期同日基準）

在最近 28 天獨立驗證期間，模型於次日預測（`h=1`）的平均誤差維持於 **5% 以內**（入境 4.76%、出境 4.26%），於三個預測週期均顯著優於傳統「上星期同日」基準（約 6.92%–6.98%）：

| 方向 | 預測期 | WMAPE (%) | 上星期基準 (%) | MAE（人次） | MASE | 80% 區間覆蓋率 | 90% 區間覆蓋率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 入境 (Arrival) | 1 日 (`h=1`) | **4.76** | 6.92 | 2,667 | 0.69 | 82.1% | 92.9% |
| 入境 (Arrival) | 2 日 (`h=2`) | **6.18** | 6.92 | 3,461 | 0.89 | 78.6% | 100.0% |
| 入境 (Arrival) | 3 日 (`h=3`) | **5.60** | 6.92 | 3,133 | 0.81 | 85.7% | 96.4% |
| 出境 (Departure) | 1 日 (`h=1`) | **4.26** | 6.98 | 2,396 | 0.61 | 85.7% | 96.4% |
| 出境 (Departure) | 2 日 (`h=2`) | **5.84** | 6.98 | 3,287 | 0.84 | 96.4% | 100.0% |
| 出境 (Departure) | 3 日 (`h=3`) | **5.84** | 6.98 | 3,284 | 0.84 | 92.9% | 100.0% |

* **平日 vs. 週末（`h=1`）**：入境平日平均誤差為 **3.77%**，週末為 **6.24%**；出境平日為 **3.34%**，週末為 **5.77%**，反映週末消閒及突發出行波幅較平日高。
* **全體 6 大陸路口岸橫向表現（`h=1`）**：全部 6 個口岸合計平均誤差為 **3.66%（入境）** 及 **3.23%（出境）**。大型口岸以羅湖最為平穩（入境 2.34%），福田（3.50%）、香園圍（3.92%）、深圳灣（4.41%）、皇崗（4.76%）次之；文錦渡因客量基數最小，相對誤差為 6.68%。

#### 5.2 六款模型公平基準對照（皇崗 `h=1..3` 三期平均 WMAPE %）

所有模型均於同一時間切分點（`2026-11-11`）與完全相同的無洩漏特徵下訓練及評估：

| 模型 | 入境 (Arrival) | 出境 (Departure) |
| --- | ---: | ---: |
| 上星期同日 (Seasonal Naive `lag_7`) | 6.92 | 6.98 |
| 過去四週同星期平均 (4-Week Same-DOW Mean) | 7.49 | 5.31 |
| 對數殘差線性回歸 (Ridge) | 14.92 | 18.40 |
| XGBoost（對數殘差） | **4.89** | 5.62 |
| **LightGBM（生產環境部署模型）** | 5.51 | **5.31** |
| 混合模型 (LightGBM + XGBoost + 上星期) | 5.48 | 5.45 |

> **模型選型評估**：於本系統的驗證框架中，LightGBM 在預測準確度、營運穩定性與維護成本之間取得更佳平衡——於出境三期平均（5.31%）及入境次日預測（`h=1`：4.76% vs. XGBoost 5.09%）均取得最穩定的整體表現；XGBoost 則在入境 `h=2` 誤差較低。由於三合一混合模型在雙向均未能帶來顯著增益，為確保生產環境 API 程式碼路徑單一且便於模型治理，線上服務統一採用 **LightGBM (`direct_lgbm_3d`)**。

#### 5.3 新大樓啟用後的真實 3 日滾動預測（Expanding Windows）

於 2026-11-11 至 12-05 期間進行 9 個不重疊視窗的滾動驗證（每個視窗嚴格僅使用開始日前的歷史數據訓練）：

| 方向 | 模型 3 日 MAPE (%) | 上星期基準 MAPE (%) | MAE（人次） |
| --- | ---: | ---: | ---: |
| 入境 (Arrival) | **5.02** | 7.26 | 2,775 |
| 出境 (Departure) | **4.88** | 6.94 | 2,766 |

#### 5.4 結構性變化冷啟動壓力測試（訓練截止於 2026-10-11 新大樓啟用前夕）

| 測試時段 | 入境 WMAPE (%) | 出境 WMAPE (%) | 入境 80% 區間覆蓋率 |
| --- | ---: | ---: | ---: |
| 啟用首 7 日 | 38.92 | 43.02 | 0.0% |
| 第 7 日之後（51 日） | 7.90 | 6.29 | 68.6% |
| 全部 58 個新大樓日子 | 11.21 | 10.69 | 60.3% |

**失效模式分析**：模型於新聯檢大樓啟用首週出現明顯系統性低估（入境低估約 39%、出境約 43%，且 80% 區間未能涵蓋該週實際波動），反映歷史訓練資料未能涵蓋通關容量躍升後的結構性需求變化（同期的上星期基準誤差亦達 58% 與 53%）。當 `lag_7` 進入新常態時期後，模型誤差迅速收斂並優於基準線。該階段驗證結果顯示單一歷史回歸模型對突發性制度變化的適應能力有限，為後續漂移監測、冷啟動先驗機制與重訓策略設計提供重要依據。

* **宏觀旁證研究**：香港居民北上出境人次與本港零售業銷貨額僅呈微弱負相關（滯後 1 至 3 個月相關係數約為 `-0.09` 至 `-0.11`），該結果僅作管理層背景參考，未納入預測特徵。

#### 5.5 模型可解釋性、樣本外特徵重要性與領域敏感度測試（`h=1`）

為避免內建分裂次數（Split Count）對連續特徵的評估偏差，平台透過 `python -m src.explain` 在最近 28 天獨立驗證集上執行 **樣本外置換重要性（Holdout Permutation ΔWMAPE）**、**全局 SHAP 蜂群圖**及**領域情境壓力測試**（完整數據見 [EXPLAINABILITY.md](EXPLAINABILITY.md)）：

* **核心驅動特徵（樣本外 ΔWMAPE，隨機置換特徵後誤差上升幅度）**：
  * **入境 (Arrival)**：`lag_1_over_lag_7` (**+7.58 pp**)、`dow` (**+6.90 pp**)、`is_hk_long_weekend_last_day` (**+1.34 pp**)、`futian_lag7` (**+1.12 pp**，驗證跨口岸溢出訊號具實質貢獻)、`cny_hkd_lag1` (+0.05 pp)。
  * **出境 (Departure)**：`lag_1_over_lag_7` (**+7.95 pp**)、`dow` (**+3.78 pp**)、`is_hk_block_first_day` (**+1.82 pp**)、`is_hk_long_weekend_last_day` (**+1.36 pp**)、`is_friday` (+0.44 pp)、`futian_lag7` (+0.29 pp)。
  * **可剪枝候選特徵**：`land_total_lag1` (-0.036 pp) 與 `shenzhen_bay_lag1` (-0.042 pp) 在入境驗證集上略微拖累誤差，已列為後續特徵精簡目標。

| 情境壓力測試（皇崗平日基準） | 入境客流變化 (Arrival) | 出境客流變化 (Departure) | 業務合理性檢核 |
| --- | ---: | ---: | --- |
| 8 號風球 (`tc_signal_max: 0 → 8`) | **-12.24%** (-5,713) | **-14.66%** (-7,198) | 惡劣天氣顯著抑制雙向過境需求 |
| 3 號風球 (`tc_signal_max: 0 → 3`) | -2.70% (-1,259) | -0.97% (-478) | 輕微回落，影響幅度嚴格小於 8 號風球 |
| 暴雨 (`rain_mm: 0 → 80mm`) | **-6.46%** (-3,015) | **-8.96%** (-4,401) | 大雨抑制短期出行意願 |
| 香港公眾假期前夕 (`is_hk_holiday_eve: 0 → 1`) | -0.09% (-44) | **+12.11%** (+5,950) | 假期前夕北上出境潮 |
| 香港公眾假期 (`is_hk_holiday: 0 → 1`) | **+23.00%** (+10,738) | -0.44% (-217) | 假期入境回流高峰 |
| 香港長週末最後一日 (`0 → 1`) | **+16.28%** (+7,600) | **-7.86%** (-3,858) | 典型不對稱返港潮（入境升、出境降） |
| 人民幣匯率 30 日變動 (`±3%`) | -0.79% / -0.11% | -0.88% / -0.29% | 匯率屬中長期效應，1–3 日短期敏感度低 |

#### 5.6 商業價值、架構取捨與模型治理現況

* **營運與商業價值（Risk-Aware Operations）**：
  * **改善人力與運力配置**：與傳統「星期同比基準（`lag_7`）」相比，模型於皇崗次日出境預測（`h=1`）將日均誤差由 **3,926 人次降至 2,396 人次**（MASE `0.61`，每日可額外減少約 **1,530 名旅客**的估算誤差）；入境預測誤差則由 **3,877 人次降至 2,667 人次**（每日減少約 **1,210 名旅客**的誤差），為前線櫃檯排班及跨境穿梭巴士調度提供更可靠的數據依據。
  * **量化預測不確定性以支援風險管理**：系統同時提供點預測及經校準的 **80% / 90% 預測區間**，營運方可按點預測編排常態班次，並以 **90% 上界**作為高峰備援人手與加班車的緩衝水位；同時將系統偏差（Bias）由早期版本的 `-6.5%` 收斂至 `-1.8% ~ -2.5%`，減低人手長期低配的營運風險。
* **模型架構取捨（為何優先採用梯度提升樹而非深度時序模型）**：
  * 經比較多種模型架構（線性模型、梯度提升樹、集成混合及零樣本時序基礎模型）後，本方案優先採用梯度提升樹模型（LightGBM）。本資料集屬中小型多變量表格式時序（單一口岸約 1,400 筆有效日紀錄，且高度依賴雙地假期、風球與制度斷點等外生離散事件）；於目前資料規模下，梯度提升樹在預測表現、訓練與推理成本（CPU 秒級重訓）及可解釋性之間取得更佳平衡，因此更適合作為生產環境的首選方案。系統亦保留 `colab/zero_shot_baseline.py`，作為 Chronos-Bolt-Small 與 TimesFM 等零樣本基礎模型的可選對照管線。
* **現行輕量 MLOps 與模型治理路徑**：
  * **已落地機制**：GitHub Actions 定時數據採集、本地只增不刪（append-only）天氣預報審計日誌、`mtime` 快取模型熱重載、`/model/info` 模型治理狀態端點、JSON 結構化指標存檔，以及 7 項防洩漏與 API 契約單元測試。
  * **生產級延伸路線**：後續可接入 MLflow（實驗追蹤與 Model Registry）、自動化資料漂移監控（PSI / 滾動 WMAPE 告警）及定時重訓管線。

---

### 6. 生產環境服務、互動式儀表板與 API 端點

執行 `python -m uvicorn src.api:app --reload` 後，瀏覽 `http://127.0.0.1:8000/` 即可開啟內建的單頁式決策儀表板（`dashboard/index.html`），提供：
- **實時口岸狀態表**：即時串接皇崗、福田、深圳灣的居民與訪客出入境輪候級別（Normal / Busy / Very Busy）。
- **未來 24 小時過關時段建議**：顯示推薦口岸、時段與 24 小時評分長條圖（輪候分類模型未滿 200 筆快照前由時鐘規則提供基線建議）。
- **未來 3 日客流與不確定性視覺化**：支援切換出境／入境，以水平刻度條直觀呈現點預測與 80%／90% 共形預測區間。
- **模型與數據審計列**：即時顯示生產模型訓練截止日、本地天氣預報與匯率覆蓋範圍，以及輪候快照累積進度。

#### FastAPI 主要端點

| 方法與路徑 | 功能說明 |
| --- | --- |
| `GET /` | 回傳互動式 Web 決策儀表板 (`dashboard/index.html`) |
| `GET /forecast/daily` / `POST /forecast/daily` | 取得指定口岸、方向及天數（預設 3 日）的點預測與 80%／90% 預測區間 |
| `GET /live/status` | 即時擷取並解析入境處各陸路口岸居民／訪客輪候狀態 |
| `POST /predict/congestion` | 預測指定時間與口岸的輪候擁擠級別與類別機率（需先訓練 `queue_model.joblib`） |
| `GET /recommend/cross` | 回傳未來 24 小時最佳過關口岸與時段建議 |
| `GET /model/info` | 回傳目前部署模型的元數據、本地天氣／匯率檔案範圍及輪候快照累積筆數 |

---

### 7. 模型治理限制與後續優化方向

#### 已知限制
- **重大結構變化首週的冷啟動限制**：於新口岸啟用首 7 日內，單一歷史模型出現約四成低估，且首週入境 80% 區間覆蓋率為 0%，該階段須配合營運先驗規則而非單獨依賴模型輸出。
- **輪候分類器尚未啟用**：因官方無歷史輪候存檔，須待 GitHub Actions 累積滿 200 筆有標籤快照（`MIN_ROWS = 200`）後方可訓練分類模型並取代現有時鐘規則。
- **未併入深圳官方數據**：受限於深圳開放平台 `appKey` 註冊門檻，暫無內地側口岸實時或貨車數據。
- **驗證視窗未涵蓋長假期**：最近 28 天驗證期內並無香港或內地公眾假期，尚無法於獨立樣本外驗證黃金週極端客流表現。
- **匯率序列截止**：金管局檔案目前止於 2026-11-30，12 月預測未能讀取最新匯率更新。
- **多日預測區間偏保守**：`h=2` 與 `h=3` 的共形區間覆蓋率常達 96%–100%，區間寬度較理論名義值（80% / 90%）更保守。
- **經驗超參數與未追蹤模型檔**：新大樓樣本權重 `3.0` 為設定參數而非自動調優值；`.joblib` 模型檔已列入 `.gitignore`（`artifacts/`），下載專案後須先執行訓練指令。

#### 後續優化方向
1. **啟用輪候擁擠度分類模型**：持續透過自動化排程累積滿 200 筆快照後，訓練 LightGBM 分類器並正式取代時鐘規則。
2. **建立結構性變化首 14 日保護機制**：針對未來同類口岸擴建或通關政策突變，為首 14 日設計獨立的先驗預測或動態擴寬的冷啟動不確定性區間，並納入漂移監控告警。
3. **特徵消融與精簡（Feature Pruning）**：對人民幣匯率、9 日天氣預報及樣本外 ΔWMAPE 為負值的候選特徵進行消融測試，僅保留對獨立驗證誤差有實質貢獻的特徵。
4. **黃金週獨立切片驗證**：待下一個內地黃金週落入驗證視窗後，獨立發布該假期切片的預測誤差與覆蓋率報告。
5. **可選的雙模型部署**：若未來業務需要維護多模型族，可評估將入境預測獨立切換為三期平均誤差較低的 XGBoost。

---

### 8. 快速開始與驗證

下載專案後，請依序執行以下指令完成特徵建置、數據擷取、模型訓練、評估測試並啟動 API：

```bash
pip install -r requirements.txt
python -m src.features
python -m src.collect_weather
python -m src.collect_fx
python -m src.train_daily
python -m src.evaluate
python -m src.benchmark
python -m src.explain
python -m unittest discover -s tests -v
python -m uvicorn src.api:app --reload
```

啟動後請開啟 `http://127.0.0.1:8000/` 檢視決策儀表板，或呼叫 `GET /forecast/daily`（預設回傳未來 3 日預測）。

---

## English

### 1. Project Background & Objectives

Huanggang Port (listed as `Lok Ma Chau` in Hong Kong Immigration Department daily statistics) is the only 24-hour land boundary control point between Shenzhen and Hong Kong. Because Futian (`Lok Ma Chau Spur Line`) closes at 22:30 and Lo Wu closes at midnight, late-night cross-border passengers naturally spill over onto Huanggang.

On **12 October 2026**, the rebuilt Huanggang joint-inspection building opened under a "joint inspection, one-time release" clearance model. In the daily passenger dataset, the port name transitions from `Lok Ma Chau` to `Huanggang` on that date (with both names appearing on 12 October), and average daily total traffic jumped ~2.47x from **43,523** (September 2026 mean) to **107,343** (12 Oct – 8 Dec 2026 mean).

This project delivers an **auditable, leak-free decision-support system** for border operations teams and travellers:
1. **1-to-3-day passenger volume forecasting**: Point predictions paired with calibrated 80% and 90% prediction intervals, strictly benchmarked against a seasonal naive baseline (`lag_7`).
2. **Live queue monitoring & crossing recommendation**: Periodic collection of 15-minute Immigration Department queue feeds powering a live status table and 24-hour best-time-to-cross bar.
3. **Transparent failure reporting**: Quantifying exact cold-start under-prediction during the opening week rather than masking regime-shift limitations.

*(All metrics below reflect a full re-run on 10 December 2026 under strict chronological splits with zero temporal leakage.)*

---

### 2. System Architecture & Repository Structure

The repository covers the full ML lifecycle from ingestion and feature engineering to conformal calibration, multi-model benchmarking, automated testing, and FastAPI serving:

```text
├── .github/workflows/
│   └── collect_queue.yml      # GitHub Actions cron (*/15 * * * *) collecting live queue snapshots
├── colab/
│   └── zero_shot_baseline.py  # Optional Colab zero-shot comparison (Chronos-Bolt-Small / TimesFM / Prophet)
├── dashboard/
│   └── index.html             # Interactive single-page dashboard (live status, best-time bar, 3-day bands)
├── src/
│   ├── etl.py                 # Joins ImmD, Transport Dept, HKO, HKMA, and C&SD open datasets
│   ├── ports.py               # Port crosswalks, operating hours, and feature lists (54 daily / 19 queue)
│   ├── features.py            # Horizon-safe lags, cross-port shares, HK/CN calendars, weather & regime features
│   ├── collect_weather.py     # Caches HKO 9-day forecast locally for offline inference
│   ├── collect_fx.py          # Fetches HKMA daily CNY/HKD exchange rates
│   ├── collect_queue.py       # Appends 15-min ImmD resident/visitor queue snapshots to CSV / SQLite
│   ├── train_daily.py         # Trains Direct Multi-Horizon LightGBM (h=1,2,3), Ridge, quantiles & SHAP plots
│   ├── train_queue.py         # Congestion classifier trainer (activates once 200 labelled snapshots exist)
│   ├── forecast.py            # Multi-horizon inference & Split Conformal interval calibration
│   ├── evaluate.py            # 4-view evaluation (Business / ML / Coverage / Benchmark) & cold-start test
│   ├── benchmark.py           # 6-model fair comparison on identical chronological cut and features
│   ├── explain.py             # Out-of-sample global SHAP, permutation ΔWMAPE & domain stress tests
│   ├── retail_lag.py          # Side study correlating northbound HK departures with HK retail sales
│   └── api.py                 # FastAPI endpoints and model/data audit metadata
└── tests/
    └── test_pipeline.py       # 7 unit tests (lag leakage, holiday flags, closure boundaries, bands & API)
```

---

### 3. Data Sources & Integration

Training relies exclusively on **official Hong Kong open data**. Shenzhen open data requires a portal `appKey` and is not included in this repository.

| Source | Role | Local File |
| --- | --- | --- |
| **Immigration Dept, daily passenger traffic** | **Target**. Arrivals & departures by control point and traveller group (HK residents, Mainland visitors, other visitors). 1 Jan 2021 – 8 Dec 2026 (64,126 rows). | `data/raw/immd_daily_passenger_traffic_eng.csv` |
| **Immigration Dept, 15-min queue JSON** | **Live congestion status** (Normal / Busy / Very Busy). Historical archive is unavailable; snapshots are accumulated via GitHub Actions. | `CPQueueTimeR.json`, `CPQueueTimeV.json` |
| **Transport Dept, tables 8.1(c), 8.2, 8.3** | Monthly cross-border vehicles & Huanggang shuttle passengers. Table 8.2 is used solely as a cross-check (worst Huanggang month through Sep 2026 differs by <0.08%). | `data/raw/td_table81c_*.csv`, `td_table82_*.csv`, `td_table83_*.csv` |
| **Hong Kong Observatory (HKO)** | Sheung Shui daily temperature, HQ rainfall, tropical cyclone signals, and a cached 9-day forecast for live inference. | `data/raw/hko_temp/`, `hko_rain/`, `hko_tc_warning_signals.dat`, `hko_9day_forecast.json` |
| **HKMA** | Daily CNY/HKD rate, lagged by >= 1 day to prevent same-day leakage (series currently ends 30 Nov 2026). | `data/raw/hkma_fx_daily.json` |
| **Census & Statistics Dept, table 620-67001** | Total HK retail sales, used strictly as a side study and excluded from model features. | `data/raw/censtatd_table_620-67001_retail_sales.json` |

**Modeled Land Ports (6)**: Huanggang, Futian, Lo Wu, Shenzhen Bay, Heung Yuen Wai, and Man Kam To. Sha Tau Kok has zero passenger volume in this file; Airport, Express Rail Link, and HZMB belong to separate corridors and are excluded from the land-port pool. Training rows begin on **2023-02-06** (post-COVID quarantine-free reopening) so zero-filled pandemic years do not distort baseline levels, while lags still read earlier dates.

---

### 4. Engineering Design & Modeling Evolution

Early prototypes used a 1-step recursive 7-day LightGBM and a share-of-total decomposition; the recursive path lost to `lag_7`, and port-share multiplication failed during cold start. The current pipeline addresses these findings directly:

1. **Unified Port Series Across Rename**: Both `Lok Ma Chau` and `Huanggang` map to `port_id=huanggang`, with the overlap day (12 Oct 2026) summed into a single continuous series.
2. **Direct Multi-Horizon Over Recursion**: Separate models are trained for $h=1, 2, 3$ days ahead. All passenger lags, sister-port volumes, resident out/in ratios, weather, and FX features are shifted by at least $h$ days. A dedicated unit test verifies that mutating today's target never alters today's features.
3. **Log-Residual Target Against Last Week**: Models predict `log1p(total) - log1p(lag_7)` under L1 loss with a chronological early-stopping tail, stabilizing predictions around weekly seasonality.
4. **Regime-Shift Features & Sample Weighting**: `is_new_huanggang`, `days_since_new_port_open`, `clearance_mode`, and `is_huanggang_freight_ended` (freight ended 21 Dec 2025) capture structural breaks, with post-opening rows assigned sample weight **3.0**.
5. **54 Daily Features**: Cross-port lags and port shares, separate Hong Kong and Mainland holiday / eve / Golden Week / long-weekend block flags, Sheung Shui temperature, rainfall, cyclone signals, lagged CNY/HKD, and Transport Dept monthly vehicle/shuttle lags.
6. **Offline Weather Cache at Inference**: Training uses historical weather; live forecasting reads `hko_9day_forecast.json` locally—avoiding both yesterday-weather repetition and runtime network calls.
7. **Split Conformal Intervals**: 10/90 and 5/95 quantile models are fit prior to a 28-day calibration tail; nonconformity margins are computed on that tail and enforced such that the 90% band always contains the 80% band.
8. **SHAP Explainability**: `train_daily.py` generates `shap_waterfall_Arrival.png` and `shap_waterfall_Departure.png` in `artifacts/` to inspect per-feature contributions.

---

### 5. Evaluation Results & Key Findings

Holdout: last 28 days, trained strictly before `2026-11-11`. **WMAPE** is volume-weighted absolute percentage error; **MASE < 1** indicates beating seasonal naive (`lag_7`) on MAE; **Coverage** is the share of days falling inside the conformal band.

#### 5.1 Huanggang Direct Multi-Horizon Performance (Served LightGBM vs. Last Week)

| Direction | Horizon | WMAPE % | Last Week % | MAE (pax) | MASE | 80% Band Coverage | 90% Band Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arrival | 1 day (`h=1`) | **4.76** | 6.92 | 2,667 | 0.69 | 82.1% | 92.9% |
| Arrival | 2 days (`h=2`) | **6.18** | 6.92 | 3,461 | 0.89 | 78.6% | 100.0% |
| Arrival | 3 days (`h=3`) | **5.60** | 6.92 | 3,133 | 0.81 | 85.7% | 96.4% |
| Departure | 1 day (`h=1`) | **4.26** | 6.98 | 2,396 | 0.61 | 85.7% | 96.4% |
| Departure | 2 days (`h=2`) | **5.84** | 6.98 | 3,287 | 0.84 | 96.4% | 100.0% |
| Departure | 3 days (`h=3`) | **5.84** | 6.98 | 3,284 | 0.84 | 92.9% | 100.0% |

* **Weekday vs. Weekend (`h=1`)**: Arrival WMAPE is **3.77%** (weekday) vs. **6.24%** (weekend); Departure WMAPE is **3.34%** (weekday) vs. **5.77%** (weekend).
* **All 6 Land Ports (`h=1`)**: Combined WMAPE across all 6 ports is **3.66% (Arrival)** and **3.23% (Departure)**. Lo Wu is the most predictable major port (2.34% Arrival WMAPE), followed by Futian (3.50%), Heung Yuen Wai (3.92%), Shenzhen Bay (4.41%), Huanggang (4.76%), and Man Kam To (6.68%, due to small base volume).

#### 5.2 Six-Model Benchmark (Huanggang, Mean WMAPE % across `h=1..3`, Last 28 Days)

| Model | Arrival | Departure |
| --- | ---: | ---: |
| Same weekday last week (`lag_7`) | 6.92 | 6.98 |
| 4-week same-weekday average | 7.49 | 5.31 |
| Ridge on log residual | 14.92 | 18.40 |
| XGBoost (log residual) | **4.89** | 5.62 |
| **LightGBM (served)** | 5.51 | **5.31** |
| LightGBM + XGBoost + last week | 5.48 | 5.45 |

> **Selection Rationale**: LightGBM wins Departure overall and Arrival at `h=1` (4.76% vs. XGBoost 5.09%), while XGBoost leads Arrival at `h=2`. Because the 3-way blend failed to outperform a single GBDT in either direction, production serving standardizes on **single LightGBM (`direct_lgbm_3d`)** for a single, maintainable inference path.

#### 5.3 Post-Opening True 3-Day Expanding Windows

Mean across nine non-overlapping 3-day windows from 11 Nov to 5 Dec 2026 (each trained strictly on dates prior to window start):

| Direction | 3-Day MAPE % | Last Week MAPE % | MAE (pax) |
| --- | ---: | ---: | ---: |
| Arrival | **5.02** | 7.26 | 2,775 |
| Departure | **4.88** | 6.94 | 2,766 |

#### 5.4 Cold-Start Stress Test (Training Stops on 11 Oct 2026)

| Slice | Arrival WMAPE % | Departure WMAPE % | 80% Band Coverage (Arrival) |
| --- | ---: | ---: | ---: |
| First 7 days | 38.92 | 43.02 | 0.0% |
| After day 7 (51 days) | 7.90 | 6.29 | 68.6% |
| All 58 new days | 11.21 | 10.69 | 60.3% |

Point forecasts under-predicted by ~39% (Arrival) and ~43% (Departure) during opening week because neither the model nor `lag_7` had seen the new building's capacity jump (last-week naive erred by 58% and 53%). Once `lag_7` entered the new regime, error converged and outperformed naive.

* **Side Study**: Northbound HK-resident departures correlate only weakly with HK retail sales (`-0.09` to `-0.11` at 1–3 month lags); reported as context and excluded from model features.

#### 5.5 Explainability, Out-of-Sample Feature Importance & Sensitivity Stress Tests (`h=1`)

Rather than relying on biased tree split counts, `python -m src.explain` evaluates **out-of-sample holdout permutation importance (ΔWMAPE)**, **global SHAP beeswarm summaries**, and **domain what-if stress tests** on the last 28-day holdout (full tables in [EXPLAINABILITY.md](EXPLAINABILITY.md)):

* **Top Out-of-Sample Drivers (Holdout Permutation ΔWMAPE)**:
  * **Arrival**: `lag_1_over_lag_7` (**+7.58 pp**), `dow` (**+6.90 pp**), `is_hk_long_weekend_last_day` (**+1.34 pp**), `futian_lag7` (**+1.12 pp** — validating cross-port signal), `cny_hkd_lag1` (+0.05 pp).
  * **Departure**: `lag_1_over_lag_7` (**+7.95 pp**), `dow` (**+3.78 pp**), `is_hk_block_first_day` (**+1.82 pp**), `is_hk_long_weekend_last_day` (**+1.36 pp**), `is_friday` (+0.44 pp), `futian_lag7` (+0.29 pp).
  * **Pruning candidates**: `land_total_lag1` (-0.036 pp) and `shenzhen_bay_lag1` (-0.042 pp) slightly hurt Arrival holdout WMAPE and are flagged for removal in future iterations.

| What-If Stress Test (Huanggang Weekday Baseline) | Arrival Δ | Departure Δ | Domain Sanity Check |
| :--- | ---: | ---: | --- |
| Typhoon Signal No. 8 (`tc_signal_max: 0 → 8`) | **-12.24%** (-5,713) | **-14.66%** (-7,198) | Strong symmetric drop under severe weather |
| Typhoon Signal No. 3 (`tc_signal_max: 0 → 3`) | -2.70% (-1,259) | -0.97% (-478) | Mild drop, strictly smaller than T8 |
| Heavy Rainstorm (`rain_mm: 0 → 80mm`) | **-6.46%** (-3,015) | **-8.96%** (-4,401) | Realistic rain suppression |
| HK Holiday Eve (`is_hk_holiday_eve: 0 → 1`) | -0.09% (-44) | **+12.11%** (+5,950) | Outbound northbound rush before a holiday |
| HK Public Holiday (`is_hk_holiday: 0 → 1`) | **+23.00%** (+10,738) | -0.44% (-217) | Strong inbound surge |
| HK Long-Weekend Last Day (`0 → 1`) | **+16.28%** (+7,600) | **-7.86%** (-3,858) | Asymmetric return wave back into HK |
| HKD/CNY FX Shock (`±3%` 30d change) | -0.79% / -0.11% | -0.88% / -0.29% | Small 1–3 day sensitivity (macro acts over longer horizons) |

#### 5.6 Operational Value, Architecture Trade-offs & MLOps Posture

* **Operational & Business Impact (Risk-Aware Planning)**:
  * **Reduced Staffing & Fleet Mismatch**: Compared to the standard operational heuristic (same weekday last week, `lag_7`), `direct_lgbm_3d` (`h=1`) cuts Huanggang daily Departure error from **3,926 to 2,396 passengers/day** (MASE `0.61`, saving **~1,530 misforecast passengers/day**) and Arrival error from **3,877 to 2,667 passengers/day** (**~1,210 passengers/day** saved).
  * **Forecasting as Risk Management**: Pairing point estimates with calibrated **80% / 90% conformal bands** allows control-point managers and cross-border shuttle operators to roster baseline counters on the median while sizing contingency staff and overflow buses to the **90th-percentile upper bound**, while reducing systematic under-prediction bias from `-6.5%` to `-1.8% – -2.5%`.
* **Why Tabular GBDT Over Deep Learning (TFT / PatchTST / N-BEATS / DeepAR)**:
  * With ~1,400 post-reopening daily rows per port across 6 series and strong exogenous calendar, typhoon, and regime-shift features, this problem sits squarely in the small-to-medium tabular forecasting regime where GBDTs outperform deep sequence architectures on out-of-sample accuracy, CPU retrain speed (seconds), native missing-value handling, and SHAP interpretability. `colab/zero_shot_baseline.py` remains available for optional Chronos-Bolt / TimesFM foundation-model comparisons.
* **Current Lightweight MLOps & Production Roadmap**:
  * **Implemented**: GitHub Actions scheduled ingestion, local append-only weather audit logs, `mtime`-cached artifact serving, `/model/info` readiness telemetry, versionable JSON evaluation/benchmark/explainability reports, and 7 automated leakage/contract unit tests.
  * **Next for Enterprise Production**: MLflow experiment tracking & model registry, automated rolling-WMAPE drift alerting, and scheduled retraining triggers.

---

### 6. Serving, Interactive Dashboard & API Endpoints

Running `python -m uvicorn src.api:app --reload` serves `dashboard/index.html` at `http://127.0.0.1:8000/`, featuring:
- **Live Queue Status Table**: Real-time resident/visitor arrival and departure status across Huanggang, Futian, and Shenzhen Bay.
- **Best Time to Cross**: 24-hour scoring bar recommending the optimal port and hour (driven by a clock heuristic until 200 labelled snapshots are collected).
- **3-Day Volume Visualization**: Departure/Arrival toggle displaying point forecasts alongside 80% and 90% conformal bands.
- **Model & Data Audit Banner**: Live readout of active model `train_end`, local weather/FX ranges, and queue snapshot progress (`/model/info`).

| Method & Route | Description |
| --- | --- |
| `GET /` | Serves the interactive web dashboard (`dashboard/index.html`) |
| `GET /forecast/daily` · `POST /forecast/daily` | Returns 1–14 day (default 3) point forecasts and 80%/90% conformal intervals |
| `GET /live/status` | Fetches and parses live 15-min ImmD queue status across land ports |
| `POST /predict/congestion` | Predicts congestion class & probabilities (requires trained `queue_model.joblib`) |
| `GET /recommend/cross` | Returns optimal crossing port & hour over the next 24 hours |
| `GET /model/info` | Exposes active model metadata, local weather/FX ranges, and queue snapshot count |

---

### 7. Limitations & Roadmap

#### Limitations
- **Opening-week cold start**: Not usable for operations during the first 7 days of a major capacity break (~40% under-prediction; 0% arrival 80%-band coverage).
- **Unlabelled queue history**: The queue classifier awaits ~200 collected snapshots (`MIN_ROWS = 200`); the dashboard currently falls back to a transparent clock heuristic.
- **No Shenzhen official tables**: Blocked by Shenzhen Open Data `appKey` registration.
- **No holiday in holdout**: The 28-day validation window contains no HK or Mainland public holidays, so Golden Week performance is not proven on this slice.
- **FX series cutoff**: HKMA FX data currently ends 30 Nov 2026; December forecasts do not see updated rates.
- **Conservative multi-day bands**: 2-day and 3-day conformal intervals frequently cover 96–100% of days (wider than nominal 80%/90%).
- **Untuned regime weight & ignored artifacts**: `NEW_REGIME_WEIGHT = 3.0` is a chosen knob rather than a tuned hyperparameter; `.joblib` artifacts are gitignored (`artifacts/`), so training must be run locally after cloning.

#### Future Work
1. Continue the 15-minute queue collector to 200+ labelled snapshots, train the LightGBM queue classifier, and replace the clock heuristic.
2. Build an opening-regime prior or widened cold-start interval for the first 14 days following future capacity/policy breaks.
3. Run formal ablation tests on CNY/HKD FX and the 9-day weather cache, retaining only features that reduce holdout WMAPE.
4. Publish an isolated Golden Week holdout slice once the next Mainland holiday window falls into evaluation range.
5. Optional: serve XGBoost specifically for Arrival if maintaining a second model family is justified.

---

### 8. Quick Start & Verification

```bash
pip install -r requirements.txt
python -m src.features
python -m src.collect_weather
python -m src.collect_fx
python -m src.train_daily
python -m src.evaluate
python -m src.benchmark
python -m src.explain
python -m unittest discover -s tests -v
python -m uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000/` for the dashboard, or query `GET /forecast/daily` (returns 3 days by default).
