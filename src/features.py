"""Calendar, closure, regime, and lag features.

Lags are shifted by one day. A feature on date t never reads the target at t.
"""

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src.ports import FREIGHT_ENDED, NEW_HUANGGANG, PORT_ATTR, SZ_LAND


def closure_features(ts: datetime) -> dict:
    """Futian closes 22:30. Lo Wu closes 24:00. Both reopen 06:30.

    only_huanggang_open is 00:00-06:30, when both neighbours are shut.
    spillover_window is 23:00-02:00, the jump the brief describes.
    Those two intervals are not the same: Lo Wu is still open at 23:00.
    """
    minutes = ts.hour * 60 + ts.minute
    lsc_close = 22 * 60 + 30
    morning_open = 6 * 60 + 30
    lsc_closed = minutes >= lsc_close or minutes < morning_open
    lws_closed = minutes < morning_open
    until_lsc = (lsc_close - minutes) if minutes < lsc_close else 0
    until_lws = (24 * 60 - minutes) if minutes >= morning_open else 0
    return {
        "lsc_closed": int(lsc_closed),
        "lws_closed": int(lws_closed),
        "only_huanggang_open": int(lsc_closed and lws_closed),
        "spillover_window": int(ts.hour >= 23 or ts.hour < 2),
        "minutes_until_lsc_close": int(until_lsc),
        "minutes_until_lws_close": int(until_lws),
    }


def regime_values(port_id: str, d: date) -> dict:
    new = port_id == "huanggang" and d >= NEW_HUANGGANG
    return {
        "is_new_huanggang": int(new),
        "days_since_new_port_open": (d - NEW_HUANGGANG).days if new else 0,
        "clearance_mode": "joint" if new else "traditional",
        "is_huanggang_freight_ended": int(port_id == "huanggang" and d >= FREIGHT_ENDED),
    }


def is_block_first_day(d: date, off: set) -> int:
    """1 when d is in a weekend/holiday block and the previous day is not."""
    return int(d in off and (d - timedelta(days=1)) not in off)


def is_block_last_day(d: date, off: set) -> int:
    """1 when d is in a weekend/holiday block and the next day is not."""
    return int(d in off and (d + timedelta(days=1)) not in off)


def weekend_holiday_set(start: date, end: date, hk_days: set) -> set:
    off = set()
    d = start
    while d <= end:
        if d.weekday() >= 5 or d in hk_days:
            off.add(d)
        d += timedelta(days=1)
    return off


def hyw_ramp_lookup(daily_total: pd.Series, anchor: date, horizon: int = 90) -> dict:
    """Day-index -> traffic / median of the last 10 days in the window.

    daily_total is arrival+departure for Heung Yuen Wai, indexed by date.
    Empty dict if the window is shorter than 30 days or the level is 0.
    """
    start = pd.Timestamp(anchor)
    end = start + pd.Timedelta(days=horizon - 1)
    window = daily_total.loc[(daily_total.index >= start) & (daily_total.index <= end)].sort_index()
    if len(window) < 30:
        return {}
    level = float(window.iloc[-10:].median())
    if level <= 0:
        return {}
    return {i: float(v) / level for i, v in enumerate(window.to_numpy())}


def _ensure(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            out[col] = np.nan
    return out


def add_hk_ratio(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """7-day departure/arrival ratio of HK residents, shifted by `horizon` days.

    Rows with missing hk_residents are ignored, then the last known ratio
    is filled forward. For direct horizon h, only counts up to t - h are read.
    """
    out = df.copy()
    known = out.dropna(subset=["hk_residents"])
    if known.empty:
        out["hk_out_in_ratio_7d"] = np.nan
        return out
    wide = known.pivot_table(
        index=["date", "port_id"], columns="direction", values="hk_residents", aggfunc="sum"
    ).sort_index()
    for col in ("Arrival", "Departure"):
        if col not in wide.columns:
            wide[col] = np.nan
    parts = []
    for port, g in wide.groupby(level="port_id"):
        if "port_id" in g.index.names:
            g = g.droplevel("port_id")
        g = g.sort_index()
        dep = g["Departure"].shift(horizon).rolling(7, min_periods=1).sum()
        arr = g["Arrival"].shift(horizon).rolling(7, min_periods=1).sum()
        ratio = (dep / arr.replace(0, np.nan)).rename("hk_out_in_ratio_7d")
        parts.append(ratio.reset_index().assign(port_id=port))
    ratios = pd.concat(parts, ignore_index=True)
    out = out.drop(columns=["hk_out_in_ratio_7d"], errors="ignore")
    out = out.merge(ratios, on=["date", "port_id"], how="left")
    out = out.sort_values(["port_id", "direction", "date"])
    out["hk_out_in_ratio_7d"] = out.groupby(["port_id", "direction"])["hk_out_in_ratio_7d"].ffill()
    return out


def _add_lag_cols(out: pd.DataFrame, grouped, horizon: int = 1) -> pd.DataFrame:
    """Add lagged target features strictly from dates <= t - horizon."""
    out["lag_1"] = grouped.shift(horizon)
    out["lag_7"] = grouped.shift(7)
    out["lag_14"] = grouped.shift(14)
    out["lag_28"] = grouped.shift(28)
    out["roll7_mean"] = grouped.transform(lambda s: s.shift(horizon).rolling(7, min_periods=1).mean())
    out["roll28_mean"] = grouped.transform(lambda s: s.shift(horizon).rolling(28, min_periods=1).mean())
    dow_lags = pd.concat([grouped.shift(k) for k in (7, 14, 21, 28)], axis=1)
    out["dow_roll4_mean"] = dow_lags.mean(axis=1)
    out["lag_1_over_lag_7"] = out["lag_1"] / out["lag_7"].replace(0, np.nan)
    out["roll7_over_roll28"] = out["roll7_mean"] / out["roll28_mean"].replace(0, np.nan)
    return out


def add_cross_port_lags(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Add sister-port and land-total lagged features strictly from <= t - horizon."""
    cross_cols = [
        "land_total_lag1",
        "land_total_lag7",
        "port_share_lag1",
        "port_share_lag7",
        "lo_wu_lag7",
        "futian_lag7",
        "shenzhen_bay_lag7",
        "huanggang_lag7",
        "lo_wu_lag1",
        "futian_lag1",
        "shenzhen_bay_lag1",
    ]
    out = df.drop(columns=cross_cols, errors="ignore").copy()
    land_rows = out[out["port_id"].isin(SZ_LAND)]
    if land_rows.empty:
        for col in cross_cols:
            out[col] = np.nan
        return out
    wide = (
        land_rows.pivot_table(index=["direction", "date"], columns="port_id", values="total", aggfunc="sum")
        .sort_index()
    )
    wide["land_total"] = wide.sum(axis=1, min_count=1)
    parts = []
    for direction, g in wide.groupby(level="direction"):
        g = g.droplevel("direction").sort_index()
        f = pd.DataFrame(index=g.index)
        f["land_total_lag1"] = g["land_total"].shift(horizon)
        f["land_total_lag7"] = g["land_total"].shift(7)
        for p in ("lo_wu", "futian", "shenzhen_bay", "huanggang"):
            s = g[p] if p in g.columns else pd.Series(np.nan, index=g.index)
            f[f"{p}_lag7"] = s.shift(7)
            if p != "huanggang":
                f[f"{p}_lag1"] = s.shift(horizon)
        parts.append(f.reset_index().assign(direction=direction))
    cross = pd.concat(parts, ignore_index=True)
    out = out.merge(cross, on=["direction", "date"], how="left")
    out["port_share_lag1"] = out["lag_1"] / out["land_total_lag1"].replace(0, np.nan)
    out["port_share_lag7"] = out["lag_7"] / out["land_total_lag7"].replace(0, np.nan)
    return out


def add_series_lags(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    out = df.sort_values(["port_id", "direction", "date"]).copy()
    grouped = out.groupby(["port_id", "direction"], sort=False)["total"]
    return _add_lag_cols(out, grouped, horizon=horizon)


def add_calendar(out: pd.DataFrame, hk_days: set, cn_days: set, golden: set) -> pd.DataFrame:
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"])
    day = out["date"].dt.date
    out["dow"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["is_friday"] = (out["dow"] == 4).astype(int)
    out["is_sunday"] = (out["dow"] == 6).astype(int)
    out["is_hk_holiday"] = [int(d in hk_days) for d in day]
    out["is_cn_holiday"] = [int(d in cn_days) for d in day]
    out["is_hk_holiday_eve"] = [int((d + timedelta(days=1)) in hk_days) for d in day]
    out["is_cn_holiday_eve"] = [int((d + timedelta(days=1)) in cn_days) for d in day]
    out["is_hk_holiday_next"] = [int((d - timedelta(days=1)) in hk_days) for d in day]
    out["is_cn_holiday_next"] = [int((d - timedelta(days=1)) in cn_days) for d in day]
    out["is_cn_golden_week"] = [int(d in golden) for d in day]
    if len(out):
        off = weekend_holiday_set(min(day) - timedelta(days=1), max(day) + timedelta(days=10), hk_days)
        out["is_hk_block_first_day"] = [is_block_first_day(d, off) for d in day]
        out["is_hk_long_weekend_last_day"] = [is_block_last_day(d, off) for d in day]
    else:
        out["is_hk_block_first_day"] = []
        out["is_hk_long_weekend_last_day"] = []
    return out


def add_daily_features(
    df: pd.DataFrame, hk_days: set, cn_days: set, golden: set, ramp: dict, horizon: int = 1
) -> pd.DataFrame:
    out = _ensure(
        df,
        [
            "hk_residents",
            "rain_mm",
            "temp_c",
            "tc_signal_max",
            "cny_hkd",
            "lmc_vehicles_lag1",
            "lmc_vehicle_code_1_lag1",
            "lmc_shuttle_pax_lag1",
        ],
    )
    out["date"] = pd.to_datetime(out["date"])
    out = add_series_lags(out, horizon=horizon)
    out = add_cross_port_lags(out, horizon=horizon)
    out = add_hk_ratio(out, horizon=horizon)
    out = add_calendar(out, hk_days, cn_days, golden)
    day = out["date"].dt.date
    regime = [regime_values(p, d) for p, d in zip(out["port_id"], day)]
    regime_df = pd.DataFrame(regime)
    for col in regime_df.columns:
        out[col] = regime_df[col].to_numpy()
    attr = pd.DataFrame(
        [{"port_id": k, "is_24_hour": v["is_24_hour"], "has_direct_mtr": v["has_direct_mtr"]} for k, v in PORT_ATTR.items()]
    )
    out = out.drop(columns=["is_24_hour", "has_direct_mtr"], errors="ignore").merge(
        attr, on="port_id", how="left", sort=False
    )
    out = out.sort_values(["port_id", "direction", "date"])
    weather = out.groupby(["port_id", "direction"], sort=False)
    out["rain_mm_lag1"] = weather["rain_mm"].shift(horizon)
    out["temp_c_lag1"] = weather["temp_c"].shift(horizon)
    out["tc_signal_max_lag1"] = weather["tc_signal_max"].shift(horizon)
    out["cny_hkd_lag1"] = weather["cny_hkd"].shift(horizon)
    cny_30 = weather["cny_hkd"].shift(horizon + 30)
    out["cny_hkd_chg30"] = out["cny_hkd_lag1"] / cny_30.replace(0, np.nan) - 1.0
    out["hyw_reopen_ramp_prior"] = [
        ramp.get(n, np.nan) if p == "huanggang" and flag == 1 else 0.0
        for p, flag, n in zip(out["port_id"], out["is_new_huanggang"], out["days_since_new_port_open"])
    ]
    return out


def add_land_features(df: pd.DataFrame, hk_days: set, cn_days: set, golden: set, horizon: int = 1) -> pd.DataFrame:
    out = add_land_lags(df, horizon=horizon)
    out = out.sort_values(["direction", "date"])
    grouped = out.groupby("direction", sort=False)
    out["rain_mm_lag1"] = grouped["rain_mm"].shift(horizon)
    out["temp_c_lag1"] = grouped["temp_c"].shift(horizon)
    out["tc_signal_max_lag1"] = grouped["tc_signal_max"].shift(horizon)
    return add_calendar(out, hk_days, cn_days, golden)


def add_land_lags(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Lags of the summed land-border total. One row per date and direction."""
    out = df.sort_values(["direction", "date"]).copy()
    grouped = out.groupby("direction", sort=False)["total"]
    return _add_lag_cols(out, grouped, horizon=horizon)


def queue_feature_row(ts: datetime, port_id: str, traveler_group: str, direction: str, status_lag1, hk_days: set, cn_days: set) -> dict:
    d = ts.date()
    row = closure_features(ts)
    row.update(
        {
            "port_id": port_id,
            "traveler_group": traveler_group,
            "direction": direction,
            "hour": ts.hour,
            "minute": ts.minute,
            "dow": ts.weekday(),
            "is_weekend": int(ts.weekday() >= 5),
            "is_friday": int(ts.weekday() == 4),
            "is_sunday": int(ts.weekday() == 6),
            "is_hk_holiday": int(d in hk_days),
            "is_cn_holiday": int(d in cn_days),
            "is_new_huanggang": int(port_id == "huanggang" and d >= NEW_HUANGGANG),
            "status_lag1": status_lag1,
        }
    )
    return row


def _demo():
    night = closure_features(datetime(2026, 12, 9, 23, 15))
    assert night["lsc_closed"] == 1
    assert night["lws_closed"] == 0
    assert night["only_huanggang_open"] == 0
    assert night["spillover_window"] == 1
    assert night["minutes_until_lsc_close"] == 0
    assert night["minutes_until_lws_close"] == 45
    midnight = closure_features(datetime(2026, 12, 10, 0, 30))
    assert midnight["only_huanggang_open"] == 1
    assert midnight["lws_closed"] == 1
    assert midnight["spillover_window"] == 1
    morning = closure_features(datetime(2026, 12, 10, 10, 0))
    assert morning["lsc_closed"] == 0 and morning["lws_closed"] == 0
    assert morning["minutes_until_lsc_close"] == 750
    assert regime_values("huanggang", date(2026, 10, 11))["is_new_huanggang"] == 0
    opened = regime_values("huanggang", date(2026, 10, 12))
    assert opened["is_new_huanggang"] == 1 and opened["days_since_new_port_open"] == 0
    assert opened["clearance_mode"] == "joint"
    assert regime_values("futian", date(2026, 10, 12))["is_new_huanggang"] == 0
    off = {date(2026, 10, 2), date(2026, 10, 3), date(2026, 10, 4)}
    assert is_block_last_day(date(2026, 10, 4), off) == 1
    assert is_block_last_day(date(2026, 10, 2), off) == 0
    rows = []
    for d, dep, arr in (("2026-11-01", 10, 5), ("2026-11-02", 1, 1)):
        rows.append({"date": d, "port_id": "huanggang", "direction": "Departure", "total": dep, "hk_residents": dep})
        rows.append({"date": d, "port_id": "huanggang", "direction": "Arrival", "total": arr, "hk_residents": arr})
    feat = add_daily_features(pd.DataFrame(rows), set(), set(), set(), {})
    day1 = feat[(feat["date"] == "2026-11-02") & (feat["direction"] == "Departure")].iloc[0]
    assert day1["hk_out_in_ratio_7d"] == 2
    assert day1["lag_1"] == 10
    assert pd.isna(feat[(feat["date"] == "2026-11-01")].iloc[0]["hk_out_in_ratio_7d"])
    print("feature self-check ok")


if __name__ == "__main__":
    _demo()
