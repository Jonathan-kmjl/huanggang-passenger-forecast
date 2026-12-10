# Daily model accuracy (3-Day Direct Multi-Horizon Ensemble)

Trained strictly on days before each cut. Evaluation covers four views:
- **Business View**: WMAPE (volume-weighted error %), MAE (passengers/day), Bias %
- **ML View**: MAPE %, sMAPE %, RMSE (tail-sensitive passenger error)
- **Forecast View**: Conformalized Coverage@80 (10th–90th) and Coverage@90 (5th–95th)
- **Benchmark View**: Model vs. Seasonal Naive (`lag_7`) and MASE (`MAE / MAE_naive`)

## Last 28 days by Direct Horizon (h=1, h=2, h=3)

### Arrival

| Horizon | Blend (LGB/XGB/Naive) | WMAPE % | Naive WMAPE % | MAPE % | sMAPE % | MAE (pax) | RMSE (pax) | MASE | Bias % | Cov@80 % | Cov@90 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h=1 (Huanggang) | 1.0/0.0/0.0 | 4.76 | 6.92 | 4.62 | 4.7 | 2,667 | 3,494 | 0.688 | -1.79 | 82.1 | 92.9 |
| h=1 (All 6 ports) | 1.0/0.0/0.0 | 3.66 | 6.54 | 4.29 | 4.29 | 2,166 | 2,949 | 0.559 | -0.24 | 79.8 | 90.5 |
| h=2 (Huanggang) | 1.0/0.0/0.0 | 6.18 | 6.92 | 6.5 | 6.33 | 3,461 | 4,897 | 0.893 | -0.61 | 78.6 | 100.0 |
| h=2 (All 6 ports) | 1.0/0.0/0.0 | 4.89 | 6.54 | 5.82 | 5.75 | 2,894 | 4,070 | 0.747 | -0.28 | 83.9 | 100.0 |
| h=3 (Huanggang) | 1.0/0.0/0.0 | 5.6 | 6.92 | 5.69 | 5.73 | 3,133 | 4,217 | 0.808 | -2.21 | 85.7 | 96.4 |
| h=3 (All 6 ports) | 1.0/0.0/0.0 | 5.17 | 6.54 | 6.02 | 6.0 | 3,062 | 4,334 | 0.791 | -0.72 | 91.7 | 99.4 |

#### Arrival — h=1 breakdown by slice & port

| Slice | Days | WMAPE % | MAPE % | sMAPE % | MAE | RMSE | Bias % | Naive WMAPE % | Cov@80 % | Cov@90 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All land ports | 168 | 3.66 | 4.29 | 4.29 | 2,166 | 2,949 | -0.24 | 6.54 | 79.8 | 90.5 |
| Huanggang (ensemble) | 28 | 4.76 | 4.62 | 4.7 | 2,667 | 3,494 | -1.79 | 6.92 | 82.1 | 92.9 |
| Huanggang (LGB only) | 28 | 4.76 | 4.62 | 4.7 | 2,667 | 3,494 | -1.79 | 6.92 |  |  |
| Huanggang weekdays | 20 | 3.77 | 3.88 | 3.89 | 1,765 | 2,315 | -0.48 | 6.97 | 85.0 | 95.0 |
| Huanggang weekends | 8 | 6.24 | 6.49 | 6.73 | 4,920 | 5,416 | -3.74 | 6.85 | 75.0 | 87.5 |

| Port | Days | WMAPE % | MAPE % | sMAPE % | MAE | RMSE | Bias % | Naive WMAPE % | Cov@80 % | Cov@90 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| futian | 28 | 3.5 | 3.45 | 3.44 | 2,698 | 3,345 | 0.16 | 6.1 | 75.0 | 92.9 |
| heung_yuen_wai | 28 | 3.92 | 4.02 | 4.0 | 1,860 | 2,364 | 0.13 | 6.27 | 85.7 | 92.9 |
| huanggang | 28 | 4.76 | 4.62 | 4.7 | 2,667 | 3,494 | -1.79 | 6.92 | 82.1 | 92.9 |
| lo_wu | 28 | 2.34 | 2.4 | 2.39 | 2,303 | 2,749 | 0.37 | 5.05 | 78.6 | 92.9 |
| man_kam_to | 28 | 6.68 | 6.78 | 6.71 | 297 | 396 | 0.53 | 11.71 | 78.6 | 85.7 |
| shenzhen_bay | 28 | 4.41 | 4.45 | 4.47 | 3,174 | 3,936 | -0.6 | 8.62 | 78.6 | 85.7 |

### Departure

| Horizon | Blend (LGB/XGB/Naive) | WMAPE % | Naive WMAPE % | MAPE % | sMAPE % | MAE (pax) | RMSE (pax) | MASE | Bias % | Cov@80 % | Cov@90 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h=1 (Huanggang) | 1.0/0.0/0.0 | 4.26 | 6.98 | 3.93 | 4.03 | 2,396 | 3,394 | 0.61 | -2.52 | 85.7 | 96.4 |
| h=1 (All 6 ports) | 1.0/0.0/0.0 | 3.23 | 5.78 | 3.35 | 3.35 | 1,916 | 2,874 | 0.56 | -0.58 | 87.5 | 98.8 |
| h=2 (Huanggang) | 1.0/0.0/0.0 | 5.84 | 6.98 | 5.66 | 5.8 | 3,287 | 4,305 | 0.837 | -2.93 | 96.4 | 100.0 |
| h=2 (All 6 ports) | 1.0/0.0/0.0 | 4.09 | 5.78 | 4.33 | 4.33 | 2,421 | 3,640 | 0.707 | -0.53 | 91.7 | 99.4 |
| h=3 (Huanggang) | 1.0/0.0/0.0 | 5.84 | 6.98 | 5.79 | 5.92 | 3,284 | 4,336 | 0.836 | -2.63 | 92.9 | 100.0 |
| h=3 (All 6 ports) | 1.0/0.0/0.0 | 4.31 | 5.78 | 4.43 | 4.44 | 2,553 | 3,931 | 0.745 | -0.99 | 89.9 | 100.0 |

#### Departure — h=1 breakdown by slice & port

| Slice | Days | WMAPE % | MAPE % | sMAPE % | MAE | RMSE | Bias % | Naive WMAPE % | Cov@80 % | Cov@90 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All land ports | 168 | 3.23 | 3.35 | 3.35 | 1,916 | 2,874 | -0.58 | 5.78 | 87.5 | 98.8 |
| Huanggang (ensemble) | 28 | 4.26 | 3.93 | 4.03 | 2,396 | 3,394 | -2.52 | 6.98 | 85.7 | 96.4 |
| Huanggang (LGB only) | 28 | 4.26 | 3.93 | 4.03 | 2,396 | 3,394 | -2.52 | 6.98 |  |  |
| Huanggang weekdays | 20 | 3.34 | 3.22 | 3.26 | 1,644 | 2,152 | -0.79 | 6.47 | 90.0 | 100.0 |
| Huanggang weekends | 8 | 5.77 | 5.7 | 5.97 | 4,276 | 5,361 | -5.4 | 7.81 | 75.0 | 87.5 |

| Port | Days | WMAPE % | MAPE % | sMAPE % | MAE | RMSE | Bias % | Naive WMAPE % | Cov@80 % | Cov@90 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| futian | 28 | 2.77 | 2.56 | 2.55 | 2,170 | 3,256 | 0.01 | 5.3 | 85.7 | 100.0 |
| heung_yuen_wai | 28 | 3.11 | 3.02 | 3.0 | 1,363 | 1,912 | 0.14 | 4.92 | 92.9 | 100.0 |
| huanggang | 28 | 4.26 | 3.93 | 4.03 | 2,396 | 3,394 | -2.52 | 6.98 | 85.7 | 96.4 |
| lo_wu | 28 | 2.85 | 2.81 | 2.81 | 2,915 | 3,582 | -0.13 | 5.43 | 78.6 | 100.0 |
| man_kam_to | 28 | 4.36 | 4.39 | 4.23 | 164 | 245 | 2.27 | 6.95 | 92.9 | 96.4 |
| shenzhen_bay | 28 | 3.5 | 3.42 | 3.46 | 2,490 | 3,301 | -0.91 | 6.34 | 89.3 | 100.0 |

## Cold start on 2026-10-12 (h=1)

Training stops on 2026-10-11. Test is every later day.

### Arrival

| Slice | Days | WMAPE % | MAPE % | sMAPE % | MAE | RMSE | Bias % | Naive WMAPE % | Cov@80 % | Cov@90 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Huanggang, all new days | 58 | 11.21 | 11.19 | 12.71 | 5,979 | 8,832 | -9.92 | 14.02 | 60.3 | 86.2 |
| Huanggang, first 7 days | 7 | 38.92 | 37.27 | 46.8 | 18,364 | 20,439 | -38.92 | 57.9 | 0.0 | 57.1 |
| Huanggang, after day 7 | 51 | 7.9 | 7.61 | 8.03 | 4,279 | 5,600 | -6.45 | 8.77 | 68.6 | 90.2 |
| All land ports | 348 | 6.07 | 6.36 | 6.71 | 3,599 | 5,732 | -3.61 | 9.38 | 79.0 | 93.4 |

### Departure

| Slice | Days | WMAPE % | MAPE % | sMAPE % | MAE | RMSE | Bias % | Naive WMAPE % | Cov@80 % | Cov@90 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Huanggang, all new days | 58 | 10.69 | 10.0 | 11.52 | 5,796 | 10,467 | -7.56 | 13.88 | 74.1 | 89.7 |
| Huanggang, first 7 days | 7 | 43.02 | 40.14 | 52.11 | 23,175 | 26,850 | -43.02 | 52.72 | 28.6 | 57.1 |
| Huanggang, after day 7 | 51 | 6.29 | 5.87 | 5.95 | 3,410 | 5,064 | -2.72 | 8.58 | 80.4 | 94.1 |
| All land ports | 348 | 5.22 | 5.6 | 5.77 | 3,089 | 5,900 | -1.06 | 8.85 | 83.9 | 92.2 |

## Direct 3-day expanding windows (Huanggang, post-opening)

Copied from `artifacts/metrics.json`. Every 3-day window trains strictly on dates `< eval_start` using direct `h=1, 2, 3` ensembles.

| Direction | Eval start | Train days after open | 3-day MAPE | Last-week MAPE | MAE (pax) |
| --- | --- | ---: | ---: | ---: | ---: |
| Arrival | 2026-11-11 | 30 | 6.71 | 8.42 | 3,176 |
| Arrival | 2026-11-14 | 33 | 4.31 | 5.26 | 3,248 |
| Arrival | 2026-11-17 | 36 | 9.63 | 9.38 | 3,951 |
| Arrival | 2026-11-20 | 39 | 5.08 | 10.69 | 3,081 |
| Arrival | 2026-11-23 | 42 | 1.32 | 3.8 | 607 |
| Arrival | 2026-11-26 | 45 | 11.48 | 16.22 | 6,807 |
| Arrival | 2026-11-29 | 48 | 2.16 | 5.31 | 1,421 |
| Arrival | 2026-12-02 | 51 | 2.67 | 2.61 | 1,258 |
| Arrival | 2026-12-05 | 54 | 1.81 | 3.68 | 1,425 |
| **Arrival mean** | — | — | **5.02** | **7.26** | **2,775** |
| Departure | 2026-11-11 | 30 | 8.34 | 10.02 | 4,556 |
| Departure | 2026-11-14 | 33 | 7.44 | 10.98 | 4,909 |
| Departure | 2026-11-17 | 36 | 3.46 | 5.77 | 1,584 |
| Departure | 2026-11-20 | 39 | 3.2 | 8.94 | 1,939 |
| Departure | 2026-11-23 | 42 | 5.81 | 2.51 | 2,661 |
| Departure | 2026-11-26 | 45 | 4.63 | 8.71 | 3,039 |
| Departure | 2026-11-29 | 48 | 5.7 | 6.3 | 3,053 |
| Departure | 2026-12-02 | 51 | 0.96 | 2.82 | 488 |
| Departure | 2026-12-05 | 54 | 4.41 | 6.41 | 2,662 |
| **Departure mean** | — | — | **4.88** | **6.94** | **2,766** |
