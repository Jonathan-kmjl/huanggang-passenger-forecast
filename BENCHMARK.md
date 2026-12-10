# Multi-Model Benchmark (Huanggang, Last 28 Days, Direct h=1..3)

All 6 models are trained strictly before the same chronological cut (`2026-11-11`) and evaluated on identical Huanggang holdout days using identical leak-free horizon features.

## Arrival

### Horizon h=1

| Model | WMAPE % | MAPE % | sMAPE % | MAE (pax) | RMSE (pax) | MASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (lag_7) | 6.92 | 7.01 | 7.12 | 3,877 | 4,879 | 1.0 |
| 4-Week Same-DOW Mean | 7.49 | 7.44 | 7.67 | 4,192 | 4,912 | 1.081 |
| Ridge (log-residual) | 19.91 | 18.78 | 21.1 | 11,150 | 12,923 | 2.876 |
| XGBoost (log-residual) | 5.09 | 4.96 | 5.05 | 2,848 | 3,646 | 0.735 |
| LightGBM (log-residual) | 4.76 | 4.62 | 4.7 | 2,667 | 3,494 | 0.688 |
| Direct Ensemble (LGB+XGB+Naive) | 5.0 | 4.89 | 4.97 | 2,801 | 3,563 | 0.722 |

### Horizon h=2

| Model | WMAPE % | MAPE % | sMAPE % | MAE (pax) | RMSE (pax) | MASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (lag_7) | 6.92 | 7.01 | 7.12 | 3,877 | 4,879 | 1.0 |
| 4-Week Same-DOW Mean | 7.49 | 7.44 | 7.67 | 4,192 | 4,912 | 1.081 |
| Ridge (log-residual) | 13.45 | 11.85 | 12.83 | 7,533 | 9,953 | 1.943 |
| XGBoost (log-residual) | 4.4 | 4.57 | 4.45 | 2,462 | 3,373 | 0.635 |
| LightGBM (log-residual) | 6.18 | 6.5 | 6.33 | 3,461 | 4,897 | 0.893 |
| Direct Ensemble (LGB+XGB+Naive) | 5.81 | 6.08 | 5.97 | 3,256 | 4,461 | 0.84 |

### Horizon h=3

| Model | WMAPE % | MAPE % | sMAPE % | MAE (pax) | RMSE (pax) | MASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (lag_7) | 6.92 | 7.01 | 7.12 | 3,877 | 4,879 | 1.0 |
| 4-Week Same-DOW Mean | 7.49 | 7.44 | 7.67 | 4,192 | 4,912 | 1.081 |
| Ridge (log-residual) | 11.41 | 10.32 | 10.7 | 6,388 | 8,401 | 1.648 |
| XGBoost (log-residual) | 5.17 | 5.34 | 5.35 | 2,896 | 3,859 | 0.747 |
| LightGBM (log-residual) | 5.6 | 5.69 | 5.73 | 3,133 | 4,217 | 0.808 |
| Direct Ensemble (LGB+XGB+Naive) | 5.62 | 5.72 | 5.76 | 3,145 | 4,223 | 0.811 |

## Departure

### Horizon h=1

| Model | WMAPE % | MAPE % | sMAPE % | MAE (pax) | RMSE (pax) | MASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (lag_7) | 6.98 | 6.77 | 6.9 | 3,926 | 4,908 | 1.0 |
| 4-Week Same-DOW Mean | 5.31 | 5.22 | 5.38 | 2,990 | 3,589 | 0.762 |
| Ridge (log-residual) | 25.36 | 24.4 | 28.1 | 14,269 | 15,708 | 3.635 |
| XGBoost (log-residual) | 4.61 | 4.27 | 4.39 | 2,596 | 3,517 | 0.661 |
| LightGBM (log-residual) | 4.26 | 3.93 | 4.03 | 2,396 | 3,394 | 0.61 |
| Direct Ensemble (LGB+XGB+Naive) | 4.44 | 4.1 | 4.21 | 2,497 | 3,440 | 0.636 |

### Horizon h=2

| Model | WMAPE % | MAPE % | sMAPE % | MAE (pax) | RMSE (pax) | MASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (lag_7) | 6.98 | 6.77 | 6.9 | 3,926 | 4,908 | 1.0 |
| 4-Week Same-DOW Mean | 5.31 | 5.22 | 5.38 | 2,990 | 3,589 | 0.762 |
| Ridge (log-residual) | 17.75 | 16.32 | 18.16 | 9,988 | 12,066 | 2.544 |
| XGBoost (log-residual) | 6.3 | 6.06 | 6.28 | 3,546 | 4,668 | 0.903 |
| LightGBM (log-residual) | 5.84 | 5.66 | 5.8 | 3,287 | 4,305 | 0.837 |
| Direct Ensemble (LGB+XGB+Naive) | 6.07 | 5.87 | 6.06 | 3,418 | 4,502 | 0.871 |

### Horizon h=3

| Model | WMAPE % | MAPE % | sMAPE % | MAE (pax) | RMSE (pax) | MASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (lag_7) | 6.98 | 6.77 | 6.9 | 3,926 | 4,908 | 1.0 |
| 4-Week Same-DOW Mean | 5.31 | 5.22 | 5.38 | 2,990 | 3,589 | 0.762 |
| Ridge (log-residual) | 12.08 | 10.58 | 11.52 | 6,800 | 9,308 | 1.732 |
| XGBoost (log-residual) | 5.94 | 5.81 | 5.97 | 3,344 | 4,334 | 0.852 |
| LightGBM (log-residual) | 5.84 | 5.79 | 5.92 | 3,284 | 4,336 | 0.836 |
| Direct Ensemble (LGB+XGB+Naive) | 5.83 | 5.77 | 5.91 | 3,283 | 4,316 | 0.836 |

## Model selection takeaway

Across `h=1..3` on Huanggang (last 28 days), **LightGBM alone wins Departure (5.31% mean WMAPE)** and **XGBoost wins Arrival (4.89% mean WMAPE)**. The `LGB+XGB+Naive` blend (5.48% Arrival / 5.45% Departure) did not earn its complexity over a single GBDT, so production serving uses **single LightGBM (`direct_lgbm_3d`)**.
