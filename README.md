# Huanggang passenger demo

3-day Direct Multi-Horizon passenger volume forecaster for the Shenzhen land ports using official Hong Kong Immigration Department, HKO, and HKMA open data. Local path is LightGBM on CPU.

> **Status & known limits:** The 15-minute queue classifier is not trained yet (only the snapshot collector is active), and the dashboard's best-time bar currently uses a clock rule. On the new-building opening week (first 7 days from 2026-10-12), cold-start arrival error is ~44% with near-zero band coverage; after day 7 (once `lag_7` reflects the new level), the model beats last-week naive.

## Run

From this folder, after `pip install -r requirements.txt`:

1. `python -m src.features` checks the closure rules, the 2026-10-12 flag, and the lagged resident ratio.
2. `python -m src.collect_weather` caches the HKO 9-day weather forecast locally to `data/raw/hko_9day_forecast.json` (+ append-only `hko_9day_forecast_history.jsonl`) for offline audit.
3. `python -m src.collect_fx` caches official HKMA daily CNY/HKD exchange rates locally to `data/raw/hkma_fx_daily.json`.
4. `python -m src.train_daily` writes `artifacts/metrics.json`, `artifacts/daily_panel.csv`, `artifacts/daily_Arrival.joblib`, `artifacts/daily_Departure.joblib`, and a SHAP waterfall.
5. `python -m src.evaluate` writes `artifacts/evaluation.json` and `EVALUATION.md`.
6. `python -m src.benchmark` writes `artifacts/benchmark.json` and `BENCHMARK.md` (6-model comparison on identical chronological holdouts).
7. `python -m unittest discover -s tests -v` runs the leakage, 3-day forecast, weather-cache, metric, and API contract tests.
8. `python -m src.collect_queue` stores one live queue snapshot (keep `.github/workflows/collect_queue.yml` running until ~200 labelled rows exist).
9. `python -m uvicorn src.api:app --reload` then open http://127.0.0.1:8000/

`GET /forecast/daily` and `POST /forecast/daily` return the 3-day Direct Multi-Horizon forecast by default (`days=3`, configurable up to 14). `GET /model/info` exposes active model metadata, local weather/FX cache ranges, and queue snapshot readiness. Live status at `GET /live/status` works before any model exists.

## What the daily model does

- Pools Lok Ma Chau / Huanggang, Spur Line, Lo Wu, Shenzhen Bay, Heung Yuen Wai, and Man Kam To with cross-port substitution features (sister-port lagged volumes and port shares) and lagged HKMA CNY/HKD exchange rates.
- Direct Multi-Horizon LightGBM models (`h=1, 2, 3`, served as `direct_lgbm_3d`) for Arrival and Departure: each horizon shifts all passenger, cross-port, resident-ratio, FX, and weather-lag features strictly by `>= h` days to eliminate recursive error accumulation.
- Trained on log-residuals `log1p(total) - log1p(lag_7)` with L1 loss and temporal early stopping. Benchmark results (`BENCHMARK.md`) showed the ensemble blend did not beat single GBDT, so production serves LightGBM alone.
- Uses same-day historical weather in training and reads strictly from the local cached HKO 9-day forecast (`data/raw/hko_9day_forecast.json`) during inference for offline auditability.
- Quantile boosters at 0.1/0.9 (80% band) and 0.05/0.95 (90% band) are calibrated per horizon with split Conformalized Quantile Regression (28-day tail) and enforced interval nesting (`90% ⊇ 80%`).
- Rows on or after 2026-10-12 use sample weight 3.

## Colab only

`colab/zero_shot_baseline.py` and `requirements-colab.txt` hold Chronos-Bolt small, TimesFM 200M, and Prophet. Chronos-Bolt small is the one that fits in 8 GB. TimesFM is skipped if it does not fit. Do not install that file into the local environment.

## Skipped on purpose

- Prophet and neural foundation models are not in the local train path (local benchmark compares 6 tabular/seasonal baselines in `BENCHMARK.md`).
- Hierarchical MinT (`hierarchicalforecast`) is omitted; single-port log-residual LightGBM beats proportional reconciliation on the post-opening holdout.
- Parquet is not used. Queue history is a CSV plus a local SQLite file.
