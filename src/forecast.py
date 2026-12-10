"""Direct 3-day multi-horizon forecasts (plus optional recursive extension > 3d).

Reads weather forecasts strictly from the local cache (data/raw/hko_9day_forecast.json)
for full offline auditability.
"""

import numpy as np
import pandas as pd

from src.collect_weather import load_local_weather_forecast
from src.etl import load_calendars, make_land_frame
from src.features import add_daily_features, hyw_ramp_lookup
from src.ports import DAILY_FEATURES, DEFAULT_HORIZON, DIRECT_HORIZONS, LAND_FEATURES, SZ_LAND

RAW_COLS = [
    "date",
    "port_id",
    "direction",
    "total",
    "hk_residents",
    "mainland_visitors",
    "other_visitors",
    "rain_mm",
    "temp_c",
    "tc_signal_max",
    "cny_hkd",
    "lmc_vehicles_lag1",
    "lmc_vehicle_code_1_lag1",
    "lmc_shuttle_pax_lag1",
]

LAND_RAW = [
    "date",
    "direction",
    "total",
    "rain_mm",
    "temp_c",
    "tc_signal_max",
    "cny_hkd",
    "lmc_vehicles_lag1",
    "lmc_vehicle_code_1_lag1",
]

CAT_COLS = ("port_id", "clearance_mode", "traveler_group", "direction")
RIDGE_SKIP_COLS = ("days_since_new_port_open", "hyw_reopen_ramp_prior")


def prepare_X(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = df[cols].copy()
    for col in CAT_COLS:
        if col in X.columns:
            X[col] = X[col].astype("category")
    return X


def prepare_ridge_X(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    use = [c for c in cols if c not in RIDGE_SKIP_COLS]
    X = df[use].copy()
    for col in use:
        if col in CAT_COLS:
            X[col] = X[col].astype(str)
        else:
            s = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if "over" in col or "ratio" in col:
                s = s.clip(0.2, 5.0)
            X[col] = s
    return X


def predict_one(model, row: pd.DataFrame, cols: list[str]) -> float:
    return float(model.predict(prepare_X(row, cols))[0])


def predict_residual(entry, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Predict log-residual from either a single booster or an ensemble dict."""
    if isinstance(entry, dict) and "lgb" in entry:
        w_lgb, w_second, _w_naive = entry["weights"]
        X = prepare_X(df, cols)
        r_lgb = np.asarray(entry["lgb"].predict(X), dtype=float)
        if w_second > 0 and "xgb" in entry:
            r_second = np.asarray(entry["xgb"].predict(X), dtype=float)
        elif w_second > 0 and "ridge" in entry:
            r_second = np.clip(np.asarray(entry["ridge"].predict(prepare_ridge_X(df, cols)), dtype=float), -0.5, 0.5)
        else:
            r_second = 0.0
        return w_lgb * r_lgb + w_second * r_second
    return np.asarray(entry.predict(prepare_X(df, cols)), dtype=float)


def predict_total(
    entry,
    df: pd.DataFrame,
    cols: list[str],
    log_residual: bool = True,
    residual_offset: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Predict passenger counts, inverting log-residual over lag_7 when enabled."""
    raw = predict_residual(entry, df, cols)
    if not log_residual:
        return np.maximum(0.0, raw)
    base = np.log1p(np.maximum(0.0, df["lag_7"].to_numpy(dtype=float)))
    return np.maximum(0.0, np.expm1(base + raw + residual_offset))


def cqr_offset_for_df(cqr_margin, df: pd.DataFrame) -> np.ndarray:
    """Resolve scalar or port-stratified CQR margin to a per-row numpy array."""
    if isinstance(cqr_margin, dict):
        default = float(cqr_margin.get("_global", 0.0))
        if "port_id" in df.columns:
            return np.array([float(cqr_margin.get(p, default)) for p in df["port_id"]], dtype=float)
        return np.full(len(df), default, dtype=float)
    return np.full(len(df), float(cqr_margin or 0.0), dtype=float)


def context_from_panel(panel: pd.DataFrame):
    hk, cn, golden = load_calendars()
    totals = panel.groupby(["date", "port_id"])["total"].sum().unstack("port_id")
    series = totals["heung_yuen_wai"] if "heung_yuen_wai" in totals.columns else pd.Series(dtype=float)
    from src.ports import HYW_REOPEN

    ramp = hyw_ramp_lookup(series, HYW_REOPEN)
    return hk, cn, golden, ramp


def _blank_counts(row: pd.DataFrame) -> pd.DataFrame:
    out = row.copy()
    out["total"] = np.nan
    for col in ("hk_residents", "mainland_visitors", "other_visitors"):
        if col in out.columns:
            out[col] = np.nan
    return out


def _apply_local_weather(stub: pd.DataFrame, weather_fc: pd.DataFrame) -> pd.DataFrame:
    """Overlay cached HKO 9-day forecast onto future stub rows if dates match."""
    out = stub.copy()
    if weather_fc.empty:
        return out
    wf = weather_fc.set_index("date")
    for idx, d in out["date"].items():
        dt = pd.Timestamp(d)
        if dt in wf.index:
            out.at[idx, "temp_c"] = wf.at[dt, "temp_c"]
            out.at[idx, "rain_mm"] = wf.at[dt, "rain_mm"]
            out.at[idx, "tc_signal_max"] = wf.at[dt, "tc_signal_max"]
    return out


def _band(lo, mid, hi) -> tuple[float, float, float]:
    ordered = sorted((max(0.0, lo), max(0.0, mid), max(0.0, hi)))
    return ordered[0], ordered[1], ordered[2]


def direct_forecast_panel(
    panel: pd.DataFrame,
    bundle: dict,
    direction: str,
    port_id: str,
    horizon: int = DEFAULT_HORIZON,
    context=None,
    weather_fc: pd.DataFrame | None = None,
) -> list[dict]:
    """Direct multi-horizon forecast for h=1..min(horizon, max_direct), with optional recursive tail."""
    hk, cn, golden, ramp = context if context is not None else context_from_panel(panel)
    if weather_fc is None:
        weather_fc = load_local_weather_forecast()
    direct_models = bundle.get("direct", {})
    max_direct = max(direct_models.keys()) if direct_models else 0
    log_res = bool(bundle.get("log_residual", True))

    # Keep a recent history window (60 days is plenty for lag_28 + roll28 + hk_ratio).
    raw_all = panel[RAW_COLS].copy()
    raw_all["date"] = pd.to_datetime(raw_all["date"])
    last_date = raw_all[raw_all["direction"] == direction]["date"].max()
    hist_start = last_date - pd.Timedelta(days=60)
    hist_base = raw_all[raw_all["date"] >= hist_start].copy()

    # Build future stub rows for all ports so cross-port features stay aligned.
    last_rows = (
        hist_base[hist_base["direction"] == direction]
        .sort_values("date")
        .groupby("port_id", as_index=False)
        .tail(1)
    )
    points = []
    hist_running = hist_base.copy()

    for step in range(1, horizon + 1):
        target_date = last_date + pd.Timedelta(days=step)
        stubs = _blank_counts(last_rows.copy())
        stubs["date"] = target_date
        stubs = _apply_local_weather(stubs, weather_fc)

        if step <= max_direct:
            h_bundle = direct_models[step]
            # Append stubs for days 1..step so shift(step) lands exactly on last_date!
            gap_stubs = []
            for k in range(1, step + 1):
                s = _blank_counts(last_rows.copy())
                s["date"] = last_date + pd.Timedelta(days=k)
                s = _apply_local_weather(s, weather_fc)
                gap_stubs.append(s)
            frame = pd.concat([hist_base] + gap_stubs, ignore_index=True)
            featured = add_daily_features(frame, hk, cn, golden, ramp, horizon=step)
            row = featured[
                (featured["direction"] == direction)
                & (featured["port_id"] == port_id)
                & (featured["date"] == target_date)
            ]
            cqr = cqr_offset_for_df(h_bundle.get("cqr_margin", 0.0), row)
            y_abs = float(predict_total(h_bundle["ensemble"], row, DAILY_FEATURES, log_residual=log_res)[0])
            y_lo = float(predict_total(h_bundle["q10"], row, DAILY_FEATURES, log_residual=log_res, residual_offset=-cqr)[0])
            y_hi = float(predict_total(h_bundle["q90"], row, DAILY_FEATURES, log_residual=log_res, residual_offset=cqr)[0])
            # Also store all-port predictions in hist_running in case horizon > max_direct
            all_rows = featured[(featured["direction"] == direction) & (featured["date"] == target_date)]
            if not all_rows.empty:
                filled = stubs.merge(
                    all_rows[["port_id"]].assign(
                        total_hat=predict_total(h_bundle["ensemble"], all_rows, DAILY_FEATURES, log_residual=log_res)
                    ),
                    on="port_id",
                    how="left",
                )
                filled["total"] = filled["total_hat"]
                hist_running = pd.concat([hist_running, filled[RAW_COLS]], ignore_index=True)
        else:
            # Recursive extension beyond max_direct using the h=1 model
            h1_bundle = direct_models[1]
            frame = pd.concat([hist_running, stubs], ignore_index=True)
            featured = add_daily_features(frame, hk, cn, golden, ramp, horizon=1)
            all_rows = featured[(featured["direction"] == direction) & (featured["date"] == target_date)]
            row = all_rows[all_rows["port_id"] == port_id]
            cqr = cqr_offset_for_df(h1_bundle.get("cqr_margin", 0.0), row)
            y_abs = float(predict_total(h1_bundle["ensemble"], row, DAILY_FEATURES, log_residual=log_res)[0])
            y_lo = float(predict_total(h1_bundle["q10"], row, DAILY_FEATURES, log_residual=log_res, residual_offset=-cqr)[0])
            y_hi = float(predict_total(h1_bundle["q90"], row, DAILY_FEATURES, log_residual=log_res, residual_offset=cqr)[0])
            filled = stubs.merge(
                all_rows[["port_id"]].assign(
                    total_hat=predict_total(h1_bundle["ensemble"], all_rows, DAILY_FEATURES, log_residual=log_res)
                ),
                on="port_id",
                how="left",
            )
            filled["total"] = filled["total_hat"]
            hist_running = pd.concat([hist_running, filled[RAW_COLS]], ignore_index=True)

        lo, _mid, hi = _band(y_lo, y_abs, y_hi)
        points.append(
            {
                "date": pd.Timestamp(target_date).strftime("%Y-%m-%d"),
                "yhat": round(y_abs, 1),
                "yhat_absolute": round(y_abs, 1),
                "yhat_low": round(lo, 1),
                "yhat_high": round(hi, 1),
            }
        )
    return points


def forecast_port(
    panel: pd.DataFrame,
    bundle: dict,
    direction: str,
    port_id: str,
    horizon: int = DEFAULT_HORIZON,
    context=None,
) -> list[dict]:
    """Forecast `horizon` days ahead (default 3) using Direct Multi-Horizon models."""
    return direct_forecast_panel(panel, bundle, direction, port_id, horizon=horizon, context=context)


def make_land_frame_from_raw(raw: pd.DataFrame, hk, cn, golden, horizon: int = 1) -> pd.DataFrame:
    """Feature a land-total frame that already has one row per day."""
    from src.features import add_land_features

    return add_land_features(raw, hk, cn, golden, horizon=horizon)
