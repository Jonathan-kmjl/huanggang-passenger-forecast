"""Unit tests for leakage discipline, recursive forecast integrity, and API contracts."""

import unittest
from datetime import date, datetime

import joblib
import numpy as np
import pandas as pd

from src.api import ART, DailyQuery, _run_forecast, model_info, recommend
from src.collect_weather import load_local_weather_forecast
from src.features import add_daily_features, closure_features
from src.forecast import context_from_panel, forecast_port


class TestFeatureLeakage(unittest.TestCase):
    def test_lags_never_read_same_day_target(self):
        dates = pd.date_range("2026-10-01", periods=35, freq="D")
        rows = []
        for i, d in enumerate(dates):
            val = 1000 + i * 10
            rows.append({"date": d, "port_id": "huanggang", "direction": "Departure", "total": val, "hk_residents": val})
            rows.append({"date": d, "port_id": "huanggang", "direction": "Arrival", "total": val // 2, "hk_residents": val // 2})
        base = pd.DataFrame(rows)
        mutated = base.copy()
        last_day = dates[-1]
        mutated.loc[mutated["date"] == last_day, ["total", "hk_residents"]] = 9_999_999

        f1 = add_daily_features(base, set(), set(), set(), {})
        f2 = add_daily_features(mutated, set(), set(), set(), {})
        r1 = f1[(f1["date"] == last_day) & (f1["direction"] == "Departure")].iloc[0]
        r2 = f2[(f2["date"] == last_day) & (f2["direction"] == "Departure")].iloc[0]

        for col in ("lag_1", "lag_7", "lag_14", "lag_28", "roll7_mean", "roll28_mean", "dow_roll4_mean", "hk_out_in_ratio_7d"):
            self.assertAlmostEqual(float(r1[col]), float(r2[col]), places=6, msg=f"Leakage detected in {col}")

    def test_holiday_proximity_flags(self):
        hk = {date(2026, 10, 1)}
        df = pd.DataFrame(
            [
                {"date": "2026-09-30", "port_id": "huanggang", "direction": "Departure", "total": 100},
                {"date": "2026-10-01", "port_id": "huanggang", "direction": "Departure", "total": 200},
                {"date": "2026-10-02", "port_id": "huanggang", "direction": "Departure", "total": 150},
            ]
        )
        feat = add_daily_features(df, hk, set(), set(), {}).set_index("date")
        self.assertEqual(int(feat.loc["2026-09-30", "is_hk_holiday_eve"]), 1)
        self.assertEqual(int(feat.loc["2026-10-01", "is_hk_holiday"]), 1)
        self.assertEqual(int(feat.loc["2026-10-02", "is_hk_holiday_next"]), 1)

    def test_closure_features_boundaries(self):
        night = closure_features(datetime(2026, 12, 9, 23, 15))
        self.assertEqual(night["lsc_closed"], 1)
        self.assertEqual(night["lws_closed"], 0)
        self.assertEqual(night["only_huanggang_open"], 0)
        self.assertEqual(night["spillover_window"], 1)

    def test_evaluation_metrics_math(self):
        from src.metrics import mae, mape, rmse, smape, wmape

        y = [100.0, 200.0]
        yhat = [90.0, 220.0]
        self.assertAlmostEqual(mae(y, yhat), 15.0)
        self.assertAlmostEqual(wmape(y, yhat), 10.0)
        self.assertAlmostEqual(mape(y, yhat), 10.0)
        self.assertAlmostEqual(rmse(y, yhat), (250.0) ** 0.5)
        self.assertGreater(smape(y, yhat), 0.0)


class TestRecursiveForecastAndAPI(unittest.TestCase):
    def setUp(self):
        self.panel_path = ART / "daily_panel.csv"
        self.dep_path = ART / "daily_Departure.joblib"
        if not (self.panel_path.exists() and self.dep_path.exists()):
            self.skipTest("Trained artifacts not present")

    def test_3day_direct_forecast_scale_and_band_ordering(self):
        panel = pd.read_csv(self.panel_path, parse_dates=["date"])
        bundle = joblib.load(self.dep_path)
        ctx = context_from_panel(panel)
        points = forecast_port(panel, bundle, "Departure", "huanggang", horizon=3, context=ctx)
        self.assertEqual(len(points), 3)
        recent_median = float(
            panel[(panel["port_id"] == "huanggang") & (panel["direction"] == "Departure")]
            .tail(14)["total"]
            .median()
        )
        for p in points:
            self.assertLessEqual(p["yhat_low"], p["yhat"])
            self.assertLessEqual(p["yhat"], p["yhat_high"])
            self.assertGreater(p["yhat"], recent_median * 0.3)
            self.assertLess(p["yhat"], recent_median * 3.0)

    def test_local_weather_cache_parser(self):
        import json
        import tempfile
        from pathlib import Path

        sample = {
            "fetched_at": "2026-12-09T12:00:00+08:00",
            "fnd": {
                "weatherForecast": [
                    {
                        "forecastDate": "20261210",
                        "forecastMintemp": {"value": 18},
                        "forecastMaxtemp": {"value": 24},
                        "PSR": "Medium",
                    }
                ]
            },
            "warnsum": {"WTC": {"code": "TC3", "type": "Strong Wind Signal No. 3"}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hko.json"
            p.write_text(json.dumps(sample), encoding="utf-8")
            df = load_local_weather_forecast(p)
            self.assertEqual(len(df), 1)
            self.assertAlmostEqual(float(df.iloc[0]["temp_c"]), 21.0)
            self.assertAlmostEqual(float(df.iloc[0]["rain_mm"]), 8.0)
            self.assertAlmostEqual(float(df.iloc[0]["tc_signal_max"]), 3.0)

    def test_api_handlers(self):
        resp = _run_forecast(DailyQuery(direction="Departure", port_id="huanggang"))
        self.assertEqual(len(resp.points), 3)
        self.assertEqual(resp.method, "log_residual_direct_lgbm_3d")
        info = model_info()
        self.assertIn("Departure", info["daily_models"])
        self.assertGreater(info["local_fx_days"], 0)
        rec = recommend(direction="Departure", traveler_group="resident")
        self.assertIn(rec.best_port, ("huanggang", "futian", "shenzhen_bay"))
        self.assertGreater(len(rec.bar), 0)


if __name__ == "__main__":
    unittest.main()
