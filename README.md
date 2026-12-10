# Huanggang / Lok Ma Chau passenger forecast

A machine-learning demonstration: forecast daily passenger counts at Huanggang Port (Hong Kong Immigration Department name: Lok Ma Chau) for 1, 2, and 3 days ahead. The served model is LightGBM on CPU. Full tables are in [EVALUATION.md](EVALUATION.md) and [BENCHMARK.md](BENCHMARK.md). Source files are listed in [DATASETS.md](DATASETS.md).

Numbers below are from the rerun on 10 December 2026. Every score trains only on days before the test cut. A shuffled split is not used.

---

## English

### Background and aim

Huanggang is the Shenzhen–Hong Kong land crossing that stays open all night. Futian (Lok Ma Chau Spur Line) closes at 22:30 and Lo Wu closes at midnight, so late passengers are pushed onto Huanggang. On 12 October 2026 the rebuilt Huanggang joint-inspection building opened. In the daily file the control point is `Lok Ma Chau` until that day and `Huanggang` from that day. On 12 October both names have rows. This project sums them into one series.

The aim is a forecast a duty officer or a traveller can use for the next three days: a point forecast and an 80% and 90% band, checked against a same-weekday-last-week baseline, with the opening-week failure stated in numbers.

### Data sources

Training uses official Hong Kong open data. Shenzhen open data needs an account key and is not in this repository.

| Source | Role | Local file |
| --- | --- | --- |
| Immigration Department, daily passenger traffic | Target. Arrivals and departures by control point and by Hong Kong residents, Mainland visitors, and other visitors. 1 Jan 2021 – 8 Dec 2026, 64,126 rows. | `data/raw/immd_daily_passenger_traffic_eng.csv` |
| Immigration Department, 15-minute queue JSON | Live congestion labels. History is not published, so the classifier is not trained. | `CPQueueTimeR.json`, `CPQueueTimeV.json` |
| Transport Department, tables 8.1(c), 8.2, 8.3 | Monthly vehicles and the Huanggang shuttle. Table 8.2 is a cross-check, not a model feature. The worst Huanggang month through Sep 2026 differs from the daily file by under 0.08%. | `data/raw/td_table81c_*.csv`, `td_table82_*.csv`, `td_table83_*.csv` |
| Hong Kong Observatory | Sheung Shui daily temperature, headquarters rainfall, tropical-cyclone signals, and a cached 9-day forecast used at inference. | `data/raw/hko_temp/`, `hko_rain/`, `hko_tc_warning_signals.dat`, `hko_9day_forecast.json` |
| HKMA | Daily CNY/HKD rate, lagged so the forecast does not read the same day. Series currently ends 30 Nov 2026. | `data/raw/hkma_fx_daily.json` |
| Census and Statistics Department, table 620-67001 | Retail sales, used only as a side study. It is not a forecast feature. | `data/raw/censtatd_table_620-67001_retail_sales.json` |

Ports in the model: Huanggang, Futian, Lo Wu, Shenzhen Bay, Heung Yuen Wai, and Man Kam To. Sha Tau Kok is all zeros in this file. The airport, the express rail, and the Hong Kong–Zhuhai–Macao Bridge are other corridors and are left out of the land-port total.

### What was done to improve the model

The first model was a one-step LightGBM, then a recursive seven-day forecast. That week-ahead path lost to last week, and a share-of-total forecast failed on the cold start. The current pipeline is the result of those checks.

1. **One series across the rename.** `Lok Ma Chau` and `Huanggang` share `port_id=huanggang`. The overlap day is summed.
2. **Direct horizons instead of recursion.** Separate models for 1, 2, and 3 days ahead. Lags, sister-port volumes, the resident out/in ratio, weather, and FX are shifted by at least that many days. A unit test fails if today's total changes today's lags.
3. **Log residual against last week.** The target is `log1p(total) - log1p(lag_7)`, with L1 loss and a time-ordered early-stopping tail.
4. **Regime features.** `is_new_huanggang` and `days_since_new_port_open` start on 12 Oct 2026. Those rows have sample weight 3.
5. **Cross-port and calendar features.** Sister-port lags and port share, separate Hong Kong and Mainland holiday flags, Sheung Shui temperature, rainfall, cyclone signal, and lagged CNY/HKD.
6. **Weather at inference comes from a file.** Training uses the historical weather of that day. The live forecast reads `hko_9day_forecast.json`. It does not repeat yesterday's weather and it does not call the network.
7. **Model choice from a benchmark.** Six models, same cut (11 Nov 2026), same features. The blend did not beat one tree model. Production serves LightGBM only (`direct_lgbm_3d`).
8. **Split conformal intervals.** The 10/90 and 5/95 quantile models are fit before a 28-day calibration tail. The margin is computed on that tail and applied to those same models. The 90% band is forced to contain the 80% band.

### Results and findings

Holdout: last 28 days, train before 11 Nov 2026. WMAPE is the volume-weighted absolute percentage error. MASE below 1 means the model beats last week on MAE. Coverage is the share of days inside the band.

**Huanggang, served LightGBM, versus same weekday last week**

| Direction | Horizon | WMAPE % | Last week % | MAE (passengers) | MASE | 80% band coverage | 90% band coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arrival | 1 day | 4.76 | 6.92 | 2,667 | 0.69 | 82.1 | 92.9 |
| Arrival | 2 days | 6.18 | 6.92 | 3,461 | 0.89 | 78.6 | 100 |
| Arrival | 3 days | 5.60 | 6.92 | 3,133 | 0.81 | 85.7 | 96.4 |
| Departure | 1 day | 4.26 | 6.98 | 2,396 | 0.61 | 85.7 | 96.4 |
| Departure | 2 days | 5.84 | 6.98 | 3,287 | 0.84 | 96.4 | 100 |
| Departure | 3 days | 5.84 | 6.98 | 3,284 | 0.84 | 92.9 | 100 |

One day ahead, weekday arrival WMAPE is 3.77% and weekend arrival is 6.24%. Weekday departure is 3.34% and weekend departure is 5.77%. Lo Wu is the easiest large port (arrival WMAPE 2.34%). Man Kam To is the hardest (arrival 6.68%) because the counts are small.

**Mean WMAPE across the three horizons, Huanggang, last 28 days**

| Model | Arrival | Departure |
| --- | ---: | ---: |
| Same weekday last week | 6.92 | 6.98 |
| 4-week same-weekday average | 7.49 | 5.31 |
| Ridge on the log residual | 14.92 | 18.40 |
| XGBoost | **4.89** | 5.62 |
| LightGBM (served) | 5.51 | **5.31** |
| LightGBM + XGBoost + last week | 5.48 | 5.45 |

LightGBM wins departure and wins arrival at one day ahead (4.76% against XGBoost 5.09%). XGBoost wins arrival at two days, so its three-horizon average is lower. One model family is served so the API stays one code path. The blend does not win either direction.

**After the building opened, a true 3-day forecast**

Each window trains only on dates before the window. The mean of nine windows from 11 Nov to 5 Dec 2026:

| Direction | 3-day MAPE % | Last week MAPE % | MAE (passengers) |
| --- | ---: | ---: | ---: |
| Arrival | 5.02 | 7.26 | 2,775 |
| Departure | 4.88 | 6.94 | 2,766 |

**Cold start: train stops on 11 Oct 2026**

| Slice | Arrival WMAPE % | Departure WMAPE % | 80% band coverage, arrival |
| --- | ---: | ---: | ---: |
| First 7 days | 38.92 | 43.02 | 0 |
| After day 7 (51 days) | 7.90 | 6.29 | 68.6 |
| All 58 new days | 11.21 | 10.69 | 60.3 |

The first week is low by about 39% (arrival) and 43% (departure). Last week is worse still (58% and 53%), because last week is the old building. Once `lag_7` is a new-building day, the model is close to last week and slightly better. Bias stays a few percent low.

Retail sales and northbound Hong Kong-resident departures move only weakly together (correlation about −0.09 to −0.11 at lags of 1–3 months). That relationship is reported and not used as a feature.

### Limitations

- The opening week is not a usable forecast. The point is about 40% low and the 80% band missed every arrival day in that week.
- The queue classifier has no scored history. The dashboard "best time" bar is a clock rule until about 200 labelled snapshots exist.
- Shenzhen official tables are not joined. The portal requires an `appKey`.
- The last 28 days contain no Hong Kong or Mainland public holiday, so that slice is not evidence about Golden Week.
- The HKMA file ends on 30 Nov 2026, so December forecasts do not see a fresh rate.
- Sample weight 3 after 12 Oct 2026 is a chosen knob, not a tuned hyperparameter.
- Two-day and three-day bands often cover 96–100% of days. They are safe and wider than a nominal 80% band.
- Trained `.joblib` files are not in git (`artifacts/` is ignored). Clone the repo and run `python -m src.train_daily`.

### Future work

- Keep the queue collector until 200 labelled rows, then train the congestion model and replace the clock rule.
- Add a separate opening-regime forecast, or a wider prior band, for the first 14 days after a level break. Do not claim the first week with the current model.
- Ablate CNY/HKD and the 9-day weather file. Keep a feature only if holdout WMAPE falls.
- When the next Mainland golden week sits inside a holdout, publish that slice on its own.
- Optional: serve XGBoost for arrival only, if a second family is worth the extra deployment.

### Run

```text
pip install -r requirements.txt
python -m src.features
python -m src.collect_weather
python -m src.collect_fx
python -m src.train_daily
python -m src.evaluate
python -m src.benchmark
python -m unittest discover -s tests -v
python -m uvicorn src.api:app --reload
```

Open http://127.0.0.1:8000/ . `GET /forecast/daily` returns three days by default.

---

## 繁體中文

### 背景與目的

皇崗口岸在香港入境處的每日統計中稱為落馬洲管制站，是深港口岸中全晚通關的陸路口岸。福田口岸（落馬洲支線）於 22:30 關閉，羅湖於午夜關閉，夜間旅客因而集中到皇崗。2026 年 10 月 12 日，重建後的皇崗聯檢大樓啟用，實施合作查驗、一次放行。每日人次檔在該日之前的名稱是 `Lok Ma Chau`，當日起同時出現 `Huanggang`。10 月 12 日兩個名稱都有紀錄。本專案把兩筆加總成同一條口岸序列。

目的是給未來 3 日一個可核對的人次預測：點預測，加上 80% 與 90% 區間，並與「上星期同一日」比較。新大樓啟用首週預測失敗的幅度，用數字寫明，不把它說成已解決。

### 資料來源

訓練只用香港官方開放數據。深圳開放數據需要帳號金鑰，本儲存庫沒有收入。

| 來源 | 用途 | 本地檔 |
| --- | --- | --- |
| 入境事務處每日旅客人次 | 預測目標。按管制站、抵港／離港，以及香港居民、內地訪客、其他訪客劃分。2021-01-01 至 2026-12-08，64,126 行。 | `data/raw/immd_daily_passenger_traffic_eng.csv` |
| 入境事務處每 15 分鐘輪候 JSON | 實時擁擠度標籤。官方不提供歷史，因此分類模型尚未訓練。 | `CPQueueTimeR.json`、`CPQueueTimeV.json` |
| 運輸署表 8.1(c)、8.2、8.3 | 每月車輛及皇崗穿梭巴士。表 8.2 只用作核對，不進入模型。截至 2026 年 9 月，皇崗每月總和與每日檔相差少於 0.08%。 | `data/raw/td_table81c_*.csv`、`td_table82_*.csv`、`td_table83_*.csv` |
| 香港天文台 | 上水每日氣溫、總部雨量、熱帶氣旋信號，以及推理時讀取的 9 日預報快取。 | `data/raw/hko_temp/`、`hko_rain/`、`hko_tc_warning_signals.dat`、`hko_9day_forecast.json` |
| 金管局 | 每日人民幣兌港元，滯後一日才入模，避免用到當日匯率。序列目前至 2026-11-30。 | `data/raw/hkma_fx_daily.json` |
| 政府統計處表 620-67001 | 零售業銷貨額，只作旁證，不是預測特徵。 | `data/raw/censtatd_table_620-67001_retail_sales.json` |

模型內的口岸：皇崗、福田、羅湖、深圳灣、香園圍、文錦渡。沙頭角在本檔全為 0。機場、高鐵西九龍、港珠澳大橋屬其他通道，不計入陸路口岸合計。

### 為改進模型做過的事

最初是一日向前的 LightGBM，再遞迴推出 7 日。該 7 日路徑輸給「上星期同一日」，用口岸佔比去乘總量的做法在冷啟動時失敗。現行程式是這些檢查之後的結果。

1. **改名前後仍是同一條序列。** `Lok Ma Chau` 與 `Huanggang` 都對應 `port_id=huanggang`。重疊的那一日加總。
2. **直接多期，不再遞迴。** 1 日、2 日、3 日各有一個模型。人次、鄰港口岸、居民出境／入境比、天氣、匯率的滯後至少等於該預測期。若當日總人次改動了當日滯後，單元測試會失敗。
3. **相對上星期的對數殘差。** 目標是 `log1p(total) - log1p(lag_7)`，損失為 L1，並用時間順序的尾段做早停。
4. **結構斷點。** `is_new_huanggang` 與 `days_since_new_port_open` 由 2026-10-12 起。這些列的樣本權重為 3。
5. **跨口岸與雙曆特徵。** 鄰港滯後與口岸份額、香港與內地假期分開標記、上水氣溫、雨量、氣旋信號、滯後的人民幣匯率。
6. **推理時的天氣來自檔案。** 訓練用當日已發生的天氣。上線預測只讀 `hko_9day_forecast.json`，不重複昨日天氣，也不在預測時連網。
7. **用對照表選模型。** 六個模型、同一個切割日（2026-11-11）、同一套特徵。混合模型沒有勝過單一樹模型。上線只提供 LightGBM（`direct_lgbm_3d`）。
8. **分割式共形區間。** 10/90 與 5/95 分位數模型先在校正尾段之前擬合，邊際在該 28 日尾段上計算，並套回這兩個模型。90% 區間被約束為包含 80% 區間。

### 結果與發現

驗證集為最近 28 日，訓練停在 2026-11-11 之前。WMAPE 是按人次加權的絕對百分比誤差。MASE 小於 1 表示 MAE 優於上星期同一日。覆蓋率是落在區間內的日數比例。

**皇崗，上線的 LightGBM，對比上星期同一日**

| 方向 | 預測期 | WMAPE % | 上星期 % | MAE（人次） | MASE | 80% 區間覆蓋 % | 90% 區間覆蓋 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 入境 | 1 日 | 4.76 | 6.92 | 2,667 | 0.69 | 82.1 | 92.9 |
| 入境 | 2 日 | 6.18 | 6.92 | 3,461 | 0.89 | 78.6 | 100 |
| 入境 | 3 日 | 5.60 | 6.92 | 3,133 | 0.81 | 85.7 | 96.4 |
| 出境 | 1 日 | 4.26 | 6.98 | 2,396 | 0.61 | 85.7 | 96.4 |
| 出境 | 2 日 | 5.84 | 6.98 | 3,287 | 0.84 | 96.4 | 100 |
| 出境 | 3 日 | 5.84 | 6.98 | 3,284 | 0.84 | 92.9 | 100 |

一日向前：入境平日 WMAPE 為 3.77%，週末為 6.24%。出境平日為 3.34%，週末為 5.77%。大型口岸中羅湖最易（入境 WMAPE 2.34%）。文錦渡最難（入境 6.68%），因為基數小。

**三個預測期的平均 WMAPE，皇崗，最近 28 日**

| 模型 | 入境 | 出境 |
| --- | ---: | ---: |
| 上星期同一日 | 6.92 | 6.98 |
| 四週同星期平均 | 7.49 | 5.31 |
| 對數殘差的 Ridge | 14.92 | 18.40 |
| XGBoost | **4.89** | 5.62 |
| LightGBM（上線） | 5.51 | **5.31** |
| LightGBM + XGBoost + 上星期 | 5.48 | 5.45 |

LightGBM 在出境，以及在入境的一日預測上勝出（4.76%，XGBoost 為 5.09%）。XGBoost 在入境的兩日預測上較好，所以三期平均較低。上線只保留一個模型族，介面只有一條路徑。混合模型在兩個方向都沒有勝出。

**新大樓啟用之後的真正 3 日預測**

每個窗口只用窗口開始前的日期訓練。2026-11-11 至 12-05 共九個窗口的平均：

| 方向 | 3 日 MAPE % | 上星期 MAPE % | MAE（人次） |
| --- | ---: | ---: | ---: |
| 入境 | 5.02 | 7.26 | 2,775 |
| 出境 | 4.88 | 6.94 | 2,766 |

**冷啟動：訓練停在 2026-10-11**

| 切片 | 入境 WMAPE % | 出境 WMAPE % | 入境 80% 區間覆蓋 % |
| --- | ---: | ---: | ---: |
| 首 7 日 | 38.92 | 43.02 | 0 |
| 第 7 日之後（51 日） | 7.90 | 6.29 | 68.6 |
| 全部 58 個新日子 | 11.21 | 10.69 | 60.3 |

首週預測偏低約 39%（入境）及 43%（出境）。上星期同一日更差（58% 與 53%），因為上星期仍是舊大樓。當 `lag_7` 已經是新大樓的日子，模型與上星期接近，並稍好。偏差仍略為偏低。

香港居民北上出境與本港零售額只有很弱的關係（滯後 1 至 3 個月的相關約 −0.09 至 −0.11）。這項結果有報告，但不當作特徵。

### 限制

- 啟用首週不能當作業務預測。點預測約低四成，該週入境的 80% 區間一天都沒有蓋中。
- 輪候分類模型沒有已評分的歷史。「最佳過關時間」仍是時鐘規則，要到約 200 筆有標籤的快照才能訓練。
- 深圳官方表未併入。平台需要 `appKey`。
- 最近 28 日沒有香港或內地公眾假期，因此不能用這段證明黃金週的表現。
- 金管局檔止於 2026-11-30，12 月預測看不到更新的匯率。
- 2026-10-12 之後的樣本權重 3 是設定值，不是搜尋出來的超參數。
- 兩日與三日區間經常覆蓋 96% 至 100% 的日子。區間偏寬，偏安全。
- 訓練好的 `.joblib` 不在 git 內（`artifacts/` 被忽略）。克隆後請執行 `python -m src.train_daily`。

### 其後工作

- 繼續收集輪候快照，到約 200 筆再訓練分類器，並取代時鐘規則。
- 為水平斷裂後的首 14 日另建預測或更寬的先驗區間。不要用現模型宣稱首週可用。
- 對人民幣匯率與 9 日天氣預報做剔除測試。驗證集 WMAPE 下降才保留該特徵。
- 下一個內地黃金週落入驗證窗時，單獨公布該切片。
- 若值得多維護一個模型族，入境可改由 XGBoost 提供。

### 執行

```text
pip install -r requirements.txt
python -m src.features
python -m src.collect_weather
python -m src.collect_fx
python -m src.train_daily
python -m src.evaluate
python -m src.benchmark
python -m unittest discover -s tests -v
python -m uvicorn src.api:app --reload
```

開啟 http://127.0.0.1:8000/ 。`GET /forecast/daily` 預設返回 3 日。
