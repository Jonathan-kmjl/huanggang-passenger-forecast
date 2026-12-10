# Model Explainability & Stress Testing (`direct_lgbm_3d`, h=1)

All diagnostics are computed **out-of-sample** on the last 28-day holdout (`>= 2026-11-11`) using LightGBM trained strictly before the cut (`< 2026-11-11`).

## Arrival

Global SHAP beeswarm plot: `artifacts/shap_summary_Arrival.png`

### Top 12 Features — Holdout Permutation Importance (ΔWMAPE) vs. LightGBM Gain & Global SHAP

| Feature | Holdout ΔWMAPE (pp) | Std (pp) | LGB Gain % | Mean |SHAP| (log-res) |
| --- | ---: | ---: | ---: | ---: |
| `lag_1_over_lag_7` | +7.5791 | 0.6137 | 27.50% | 0.05798 |
| `dow` | +6.8956 | 0.7810 | 10.76% | 0.04156 |
| `is_hk_long_weekend_last_day` | +1.3410 | 0.3971 | 2.03% | 0.01487 |
| `futian_lag7` | +1.1198 | 0.1094 | 4.66% | 0.01302 |
| `is_weekend` | +0.2419 | 0.0473 | 0.53% | 0.0046 |
| `port_id` | +0.2168 | 0.0736 | 2.20% |  |
| `lo_wu_lag7` | +0.1044 | 0.0742 | 2.56% | 0.00774 |
| `lo_wu_lag1` | +0.0828 | 0.0296 | 1.84% |  |
| `port_share_lag7` | +0.0708 | 0.0430 | 1.20% |  |
| `month` | +0.0694 | 0.0207 | 1.26% |  |
| `hk_out_in_ratio_7d` | +0.0665 | 0.0357 | 3.83% | 0.0046 |
| `cny_hkd_lag1` | +0.0481 | 0.0134 | 1.91% |  |

> **Pruning candidates (negative ΔWMAPE on holdout):** `land_total_lag1` (-0.036 pp), `shenzhen_bay_lag1` (-0.042 pp)

### Domain Sensitivity Analysis (Huanggang Weekday What-If Stress Tests)

| Scenario | Baseline (pax) | Shocked (pax) | Δ Passengers | Δ % |
| --- | ---: | ---: | ---: | ---: |
| Typhoon Signal No. 8 (tc_signal_max: 0 -> 8) | 46,689 | 40,976 | -5,713 | -12.24% |
| Typhoon Signal No. 3 (tc_signal_max: 0 -> 3) | 46,689 | 45,431 | -1,259 | -2.70% |
| Heavy Rainstorm (rain_mm: 0 -> 80mm) | 46,689 | 43,674 | -3,015 | -6.46% |
| HK Public Holiday (is_hk_holiday: 0 -> 1) | 46,689 | 57,427 | +10,738 | +23.00% |
| HK Holiday Eve (is_hk_holiday_eve: 0 -> 1) | 46,689 | 46,645 | -44 | -0.09% |
| HK Long-Weekend Last Day (0 -> 1) | 46,689 | 54,289 | +7,600 | +16.28% |
| CN Golden Week (is_cn_golden_week: 0 -> 1) | 46,689 | 46,594 | -95 | -0.20% |
| Sister-Port Surge (+20% Lo Wu & Futian lag_1) | 46,689 | 46,849 | +160 | +0.34% |
| HKD/CNY FX Shock (cny_hkd_chg30: +3%) | 46,689 | 46,320 | -369 | -0.79% |
| HKD/CNY FX Shock (cny_hkd_chg30: -3%) | 46,689 | 46,639 | -51 | -0.11% |

## Departure

Global SHAP beeswarm plot: `artifacts/shap_summary_Departure.png`

### Top 12 Features — Holdout Permutation Importance (ΔWMAPE) vs. LightGBM Gain & Global SHAP

| Feature | Holdout ΔWMAPE (pp) | Std (pp) | LGB Gain % | Mean |SHAP| (log-res) |
| --- | ---: | ---: | ---: | ---: |
| `lag_1_over_lag_7` | +7.9526 | 0.3664 | 28.56% | 0.05138 |
| `dow` | +3.7795 | 0.3421 | 9.60% | 0.02358 |
| `is_hk_block_first_day` | +1.8210 | 0.2175 | 2.77% | 0.01441 |
| `is_hk_long_weekend_last_day` | +1.3638 | 0.1794 | 3.43% | 0.01645 |
| `is_friday` | +0.4370 | 0.0821 | 1.56% | 0.00691 |
| `futian_lag7` | +0.2942 | 0.1083 | 3.78% | 0.00695 |
| `port_id` | +0.2017 | 0.0444 | 2.21% |  |
| `futian_lag1` | +0.1930 | 0.0750 | 2.04% |  |
| `shenzhen_bay_lag7` | +0.0948 | 0.0239 | 1.67% | 0.00436 |
| `lo_wu_lag7` | +0.0929 | 0.0583 | 2.53% | 0.0046 |
| `lo_wu_lag1` | +0.0878 | 0.0456 | 2.27% | 0.00365 |
| `land_total_lag7` | +0.0673 | 0.0401 | 1.62% | 0.00499 |

### Domain Sensitivity Analysis (Huanggang Weekday What-If Stress Tests)

| Scenario | Baseline (pax) | Shocked (pax) | Δ Passengers | Δ % |
| --- | ---: | ---: | ---: | ---: |
| Typhoon Signal No. 8 (tc_signal_max: 0 -> 8) | 49,115 | 41,917 | -7,198 | -14.66% |
| Typhoon Signal No. 3 (tc_signal_max: 0 -> 3) | 49,115 | 48,637 | -478 | -0.97% |
| Heavy Rainstorm (rain_mm: 0 -> 80mm) | 49,115 | 44,714 | -4,401 | -8.96% |
| HK Public Holiday (is_hk_holiday: 0 -> 1) | 49,115 | 48,898 | -217 | -0.44% |
| HK Holiday Eve (is_hk_holiday_eve: 0 -> 1) | 49,115 | 55,065 | +5,950 | +12.11% |
| HK Long-Weekend Last Day (0 -> 1) | 49,115 | 45,257 | -3,858 | -7.86% |
| CN Golden Week (is_cn_golden_week: 0 -> 1) | 49,115 | 49,466 | +351 | +0.71% |
| Sister-Port Surge (+20% Lo Wu & Futian lag_1) | 49,115 | 49,241 | +126 | +0.26% |
| HKD/CNY FX Shock (cny_hkd_chg30: +3%) | 49,115 | 48,683 | -432 | -0.88% |
| HKD/CNY FX Shock (cny_hkd_chg30: -3%) | 49,115 | 48,971 | -144 | -0.29% |
