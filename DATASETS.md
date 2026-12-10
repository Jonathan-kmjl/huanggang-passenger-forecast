# Datasets

Downloaded 2026-12-09. Phase 1 only. No model was trained.

The daily passenger file runs from 2021-01-01 through 2026-12-08 (64,126 rows). Shenzhen open data was not downloaded. The portal returns `errorCode 10009` (`appKey不能为空`) until you register and subscribe.

## Downloaded

| File | Publisher | What it is | Source |
| --- | --- | --- | --- |
| `data/raw/immd_daily_passenger_traffic_eng.csv` | Immigration Department | Daily arrivals and departures by control point and by Hong Kong residents, Mainland visitors, other visitors. Updated daily. This file already holds history back to 2021. | https://www.immd.gov.hk/opendata/eng/transport/immigration_clearance/statistics_on_daily_passenger_traffic.csv |
| same, Traditional Chinese (not saved) | Immigration Department | Same table. | https://www.immd.gov.hk/opendata/hkt/transport/immigration_clearance/statistics_on_daily_passenger_traffic.csv |
| same, Simplified Chinese (not saved) | Immigration Department | Same table. | https://www.immd.gov.hk/opendata/hks/transport/immigration_clearance/statistics_on_daily_passenger_traffic.csv |
| `data/raw/immd_daily_passenger_traffic_dictionary.pdf` | Immigration Department | Column dictionary. | https://www.immd.gov.hk/opendata/eng/transport/immigration_clearance/data_specification_for_statistics_on_daily_passenger_traffic.pdf |
| Catalogue page | DATA.GOV.HK | Dataset `hk-immd-set5-statistics-daily-passenger-traffic`. | https://data.gov.hk/en-data/dataset/hk-immd-set5-statistics-daily-passenger-traffic |
| `data/raw/immd_cp_queue_time_resident.json` | Immigration Department | One live snapshot of resident queue status. Not a history. | https://secure1.info.gov.hk/immd/mobileapps/2bb9ae17/data/CPQueueTimeR.json |
| `data/raw/immd_cp_queue_time_visitor.json` | Immigration Department | One live snapshot of visitor queue status. Not a history. | https://secure1.info.gov.hk/immd/mobileapps/2bb9ae17/data/CPQueueTimeV.json |
| `data/raw/immd_queue_time_dictionary.pdf` | Immigration Department | Status codes and control-point keys. | https://www.immd.gov.hk/opendata/eng/transport/immigration_clearance/data_dictionary_for_land_boundary_control_points_waiting_time.pdf |
| Catalogue page | DATA.GOV.HK | Dataset `hk-immd-set28-land-boundary-control-points-waiting-time`. Updated every 15 minutes. | https://data.gov.hk/en-data/dataset/hk-immd-set28-land-boundary-control-points-waiting-time |
| `data/raw/td_table81c_lok_ma_chau_vehicles_eng.csv` | Transport Department | Table 8.1(c). Monthly Lok Ma Chau vehicles by direction and class code. Through 2026-09. | https://www.td.gov.hk/datagovhk_tis/mttd-csv/en/table81c_eng.csv |
| `data/raw/td_table82_passengers_by_control_point_eng.csv` | Transport Department | Table 8.2. Monthly passengers by control point. Cross-check only. Not a model feature. | https://www.td.gov.hk/datagovhk_tis/mttd-csv/en/table82_eng.csv |
| `data/raw/td_table83_lok_ma_chau_shuttle_eng.csv` | Transport Department | Table 8.3. Monthly Lok Ma Chau–Huanggang shuttle passengers. Through 2026-09. | https://www.td.gov.hk/datagovhk_tis/mttd-csv/en/table83_eng.csv |
| Catalogue page | DATA.GOV.HK | Monthly Traffic and Transport Digest (CSV). | https://data.gov.hk/en-data/dataset/hk-td-tis_17-monthly-traffic-and-transport-digest-csv |
| `data/raw/hko_temp/ssh_mean_temp_2021.csv` … `ssh_mean_temp_2026.csv` | Hong Kong Observatory | Daily mean temperature at Sheung Shui (station `SSH`), the north-district station. | https://data.weather.gov.hk/weatherAPI/opendata/opendata.php?dataType=CLMTEMP&station=SSH&year=2021&rformat=csv (change `year`) |
| `data/raw/hko_rain/hko_daily_rainfall_2021.csv` … `hko_daily_rainfall_2026.csv` | Hong Kong Observatory | Daily total rainfall at the Observatory headquarters. | https://data.weather.gov.hk/weatherAPI/cis/csvfile/HKO/2021/daily_HKO_RF_2021.csv (change the year in both places) |
| `data/raw/hko_tc_warning_signals.dat` | Hong Kong Observatory | Tropical cyclone warning signals since 1946. Tab-separated. Monsoon rows (`MSN`) are in the same file and are ignored by the loader. | https://www.hko.gov.hk/dps/wxinfo/climat/warndb/tc.dat |
| Database page | Hong Kong Observatory | Human-readable warning database. | https://www.hko.gov.hk/en/wxinfo/climat/warndb/warndb1.shtml |
| `data/raw/hko_warnsum_snapshot.json` | Hong Kong Observatory | Live warning summary at download time. The body is `{}`, so no warning was in force. Not a history. | https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=warnsum&lang=en |
| `data/raw/censtatd_table_620-67001_retail_sales.json` | Census and Statistics Department | Table 620-67001, total retail sales. `sv=VAL_RS` is HK$ million. The HTML "download csv" URL returned a web page, so this is the JSON API. | https://www.censtatd.gov.hk/api/get.php?id=620-67001&lang=en&full_series=1 |
| Catalogue page | DATA.GOV.HK | Retail sales table. | https://data.gov.hk/en-data/dataset/hk-censtatd-tablechart-620-67001 |

## Queue snapshot

Both JSON files use the same keys: `HGP`, `HYW`, `HZM`, `LSC`, `LWS`, `MKT`, `SBC`, `STK`. There is no `LMC` key. Sha Tau Kok (`STK`) was `99` (non-service hours). Every other key was `0` (Normal) for residents and for visitors.

Status codes, from the dictionary: `0` Normal, `1` Busy, `2` Very Busy, `4` maintenance, `99` non-service hours. Resident and visitor thresholds differ. The code is the same.

## Name map

| `port_id` | Daily CSV name | Queue key | Shenzhen side | In the model |
| --- | --- | --- | --- | --- |
| `huanggang` | `Lok Ma Chau` until 2026-10-12, and `Huanggang` from 2026-10-12 | `HGP` (legacy `LMC` if it reappears) | 皇岗口岸 | Yes |
| `futian` | `Lok Ma Chau Spur Line` | `LSC` | 福田口岸 | Yes |
| `lo_wu` | `Lo Wu` | `LWS` | 罗湖口岸 | Yes |
| `shenzhen_bay` | `Shenzhen Bay` | `SBC` | 深圳湾口岸 | Yes |
| `heung_yuen_wai` | `Heung Yuen Wai` | `HYW` | 莲塘口岸 | Yes. Ramp prior. |
| `man_kam_to` | `Man Kam To` | `MKT` | 文锦渡口岸 | Yes |
| `sha_tau_kok` | `Sha Tau Kok` | `STK` | 沙头角口岸 | No. Every daily total in this file is 0. |
| `hzmb` | Hong Kong-Zhuhai-Macao Bridge | `HZM` | Not a Shenzhen land port | No |

Express Rail Link West Kowloon is also excluded. It is another corridor, not a land control point in this pool.

Transport Department monthly codes: `LMC`, `LMCSL`, `LWT`, `SZB`, `HYW`, `MKT`. `AV` is arrival, `DB` is departure. Vehicle `BOUND_CODE` `IB` / `OB` is the same split. Vehicle class codes in table 8.1(c) are `1`, `23`, `25`, `36`. The CSV has no legend, so the code keeps the numbers and does not rename them.

## Regime shift in this file

`Lok Ma Chau` last appears on 2026-10-12. `Huanggang` first appears the same day and runs through 2026-12-08 (58 days).

| Day | `Lok Ma Chau` total | `Huanggang` total |
| --- | ---: | ---: |
| 2026-10-11 | 53,423 | 0 |
| 2026-10-12 | 10,201 | 71,638 |
| 2026-10-13 | 0 | 83,827 |

The loader sums the two names into one `huanggang` row. On 12 Oct that sum is 81,839.

September 2026 mean daily total for `Lok Ma Chau` (arrival + departure) was 43,523. The `Huanggang` name, 12 Oct through 8 Dec, averages 107,343 (median 94,011, max 161,023). That is about 2.47 times the September level, an increase of about 1.5 times. A Chinese "急升逾 1.4 倍" matches this if 倍 means the increment, not the multiple. The model does not hard-code 1.4. It uses `is_new_huanggang` (date on or after 2026-10-12) and `days_since_new_port_open`.

Heung Yuen Wai is not a clean cold start inside this file. The first day with total at least 1,000 is 2021-12-19 (10,470). On 2023-02-06 the total is 5,757. The ramp prior is anchored at 2023-02-06, the post-COVID reopening, not at the first non-zero row.

Training rows start at 2023-02-06 so the long run of COVID zeros does not set the level. Lags still see the days before that.

## Not downloaded

| Dataset | Why | Where to get it |
| --- | --- | --- |
| Shenzhen 出入境日均通關人數 `29200_51400040` | Needs `appKey` | https://opendata.sz.gov.cn/data/dataSet/toDataDetails/29200_51400040 |
| Shenzhen 陸路口岸入境旅客當年累計 `29200_51400042` | Needs `appKey` | https://opendata.sz.gov.cn/data/dataSet/toDataDetails/29200_51400042 |
| Shenzhen 陸路口岸自然週日均入境貨車量 `29200_51400039` | Needs `appKey`. Huanggang freight ended 2025-12-21, so this series stops being a passenger-congestion driver. | https://opendata.sz.gov.cn/data/dataSet/toDataDetails/29200_51400039 |
| Shenzhen 口岸出入境車輛 `29200_51400002` | Needs `appKey` | https://opendata.sz.gov.cn/data/dataSet/toDataDetails/29200_51400002 |
| 日均出境貨車 | No dataset id was verified. Do not guess one. Search the same portal. | https://opendata.sz.gov.cn/ |
| 口岸通關數據統計公報 | Web tables, not a file. | https://ka.sz.gov.cn/ |
| New Huanggang building note | Background, not a table. Passenger service from 2026-10-12 06:30. Joint inspection, one release. | https://ka.sz.gov.cn/ztzl/hgkazt/ |
| Rainstorm warning history | The database is a search form. These bulk paths all returned 404: `rainstorm.dat`, `rswarn.dat`, `wrain.dat`, `rain.dat`. Daily rainfall is the substitute. | https://www.hko.gov.hk/en/wxinfo/climat/warndb/warndb3.shtml |
| Lunar calendar bulk file | `T2026e.txt` and `2026e.txt` returned 404. The API is one date per call: `https://data.weather.gov.hk/weatherAPI/opendata/lunardate.php?date=YYYY-MM-DD`. Holiday flags come from the `holidays` package. `scripts/download_lunar.py` can pull the official strings. It was not run. | https://data.gov.hk/en-data/dataset/hk-hko-rss-gregorian-lunar-calendar-conversion-table |
| Concerts and events | No official open dataset. Weekend and Friday/Sunday evening flags are computed. | — |

`src/etl.py` function `fetch_shenzhen` downloads a Shenzhen set after you set `SZ_APP_KEY`.
