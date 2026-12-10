"""Build the daily modelling frame from the files in data/raw."""

import json
import os
from datetime import date
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src.collect_fx import load_local_fx
from src.features import add_daily_features, hyw_ramp_lookup
from src.ports import HYW_REOPEN, NAME_TO_PORT, SZ_DATASETS, SZ_LAND, TD_MONTHLY_CODE

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def load_calendars():
    import holidays

    years = range(2021, 2029)
    hk = holidays.country_holidays("HK", years=years)
    cn = holidays.country_holidays("CN", years=years)
    golden = set()
    for year in years:
        for day in range(1, 8):
            golden.add(date(year, 10, day))
    for d, name in cn.items():
        low = str(name).lower()
        if "spring" in low or "chinese new year" in low or "lunar new year" in low:
            golden.add(d)
    return set(hk.keys()), set(cn.keys()), golden


def _read_hko(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=2, encoding="utf-8-sig")
    df = df.iloc[:, :5].copy()
    df.columns = ["year", "month", "day", "value", "complete"]
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["year"])
    df["date"] = pd.to_datetime(
        {"year": df["year"].astype(int), "month": df["month"].astype(int), "day": df["day"].astype(int)},
        errors="coerce",
    )
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df.loc[df["complete"].astype(str).str.strip().ne("C"), "value"] = np.nan
    return df.dropna(subset=["date"])[["date", "value"]]


def load_weather() -> pd.DataFrame:
    temp = pd.concat([_read_hko(p) for p in sorted((RAW / "hko_temp").glob("ssh_mean_temp_*.csv"))], ignore_index=True)
    rain = pd.concat([_read_hko(p) for p in sorted((RAW / "hko_rain").glob("hko_daily_rainfall_*.csv"))], ignore_index=True)
    temp = temp.rename(columns={"value": "temp_c"}).drop_duplicates("date")
    rain = rain.rename(columns={"value": "rain_mm"}).drop_duplicates("date")
    return temp.merge(rain, on="date", how="outer")


def load_tc_signal() -> pd.DataFrame:
    """Daily maximum tropical-cyclone signal. Monsoon rows (MSN) are skipped."""
    best = {}
    path = RAW / "hko_tc_warning_signals.dat"
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 14 or parts[1] == "MSN":
            continue
        try:
            signal = int(parts[3])
            start = date(int(parts[8]), int(parts[7]), int(parts[6]))
            end = date(int(parts[13]), int(parts[12]), int(parts[11]))
        except ValueError:
            continue
        if end < start or signal <= 0:
            continue
        d = start
        while d <= end:
            best[d] = max(best.get(d, 0), signal)
            d = date.fromordinal(d.toordinal() + 1)
    if not best:
        return pd.DataFrame(columns=["date", "tc_signal_max"])
    frame = pd.DataFrame({"date": list(best), "tc_signal_max": list(best.values())})
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def _month_shift(frame: pd.DataFrame, value_col: str, out_col: str) -> pd.DataFrame:
    """Publish month M on the first day of month M+1. Later months forward-fill."""
    g = frame.rename(columns={value_col: out_col}).copy()
    g["avail_month"] = g["month"] + pd.offsets.MonthBegin(1)
    return g[["avail_month", "direction", out_col]]


def load_vehicles() -> pd.DataFrame:
    veh = pd.read_csv(RAW / "td_table81c_lok_ma_chau_vehicles_eng.csv", encoding="utf-8-sig")
    veh["month"] = pd.to_datetime(veh["YR_MTH"].astype(str), format="%Y%m")
    veh["direction"] = veh["BOUND_CODE"].map({"IB": "Arrival", "OB": "Departure"})
    veh["code"] = pd.to_numeric(veh["VEHICLE_CLASS_CODE"], errors="coerce")
    all_v = veh.groupby(["month", "direction"], as_index=False)["NO_VEHICLE"].sum()
    code1 = (
        veh[veh["code"] == 1]
        .groupby(["month", "direction"], as_index=False)["NO_VEHICLE"]
        .sum()
    )
    # Codes 1, 23, 25, 36 have no legend in the CSV. Code 1 is the large
    # persistent series. Do not rename it to a vehicle class.
    out = _month_shift(all_v, "NO_VEHICLE", "lmc_vehicles_lag1").merge(
        _month_shift(code1, "NO_VEHICLE", "lmc_vehicle_code_1_lag1"),
        on=["avail_month", "direction"],
        how="outer",
    )
    shuttle = pd.read_csv(RAW / "td_table83_lok_ma_chau_shuttle_eng.csv", encoding="utf-8-sig")
    shuttle["month"] = pd.to_datetime(shuttle["YR_MTH"].astype(str), format="%Y%m")
    shuttle["direction"] = shuttle["ARRIVAL_DEPART"].map({"AV": "Arrival", "DB": "Departure"})
    out = out.merge(_month_shift(shuttle, "NO_PAX", "lmc_shuttle_pax_lag1"), on=["avail_month", "direction"], how="outer")
    return out


def load_passengers() -> pd.DataFrame:
    df = pd.read_csv(RAW / "immd_daily_passenger_traffic_eng.csv")
    df = df.rename(columns=lambda c: str(c).strip())
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df["port_id"] = df["Control Point"].map(NAME_TO_PORT)
    df = df.dropna(subset=["port_id"])
    df["direction"] = df["Arrival / Departure"]
    for col in ("Hong Kong Residents", "Mainland Visitors", "Other Visitors", "Total"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df = df.rename(
        columns={
            "Hong Kong Residents": "hk_residents",
            "Mainland Visitors": "mainland_visitors",
            "Other Visitors": "other_visitors",
            "Total": "total",
        }
    )
    # Sum Lok Ma Chau + Huanggang on the overlap day (2026-10-12).
    df = df.groupby(["date", "port_id", "direction"], as_index=False)[
        ["hk_residents", "mainland_visitors", "other_visitors", "total"]
    ].sum()
    return df


def _calendar_fill(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    value_cols = ["hk_residents", "mainland_visitors", "other_visitors", "total"]
    for (port, direction), g in df.groupby(["port_id", "direction"]):
        g = g.set_index("date").sort_index()
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(idx)
        g.index.name = "date"
        g["port_id"] = port
        g["direction"] = direction
        for col in value_cols:
            g[col] = g[col].fillna(0)
        frames.append(g.reset_index())
    return pd.concat(frames, ignore_index=True)


def build_daily_panel() -> pd.DataFrame:
    df = _calendar_fill(load_passengers())
    df = df.merge(load_weather(), on="date", how="left")
    df = df.merge(load_tc_signal(), on="date", how="left")
    df["tc_signal_max"] = df["tc_signal_max"].fillna(0)
    fx = load_local_fx()
    if not fx.empty:
        df = df.merge(fx, on="date", how="left")
        df = df.sort_values(["port_id", "direction", "date"])
        df["cny_hkd"] = df.groupby(["port_id", "direction"])["cny_hkd"].ffill()
    else:
        df["cny_hkd"] = np.nan
    df["avail_month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df = df.merge(load_vehicles(), on=["avail_month", "direction"], how="left")
    df = df.sort_values(["port_id", "direction", "date"])
    for col in ("lmc_vehicles_lag1", "lmc_vehicle_code_1_lag1", "lmc_shuttle_pax_lag1"):
        df[col] = df.groupby(["port_id", "direction"])[col].ffill()
    both = (
        df.groupby(["date", "port_id"], as_index=False)["total"]
        .sum()
        .pivot(index="date", columns="port_id", values="total")
        .sort_index()
    )
    ramp = hyw_ramp_lookup(both["heung_yuen_wai"], HYW_REOPEN) if "heung_yuen_wai" in both.columns else {}
    hk_days, cn_days, golden = load_calendars()
    df = add_daily_features(df, hk_days, cn_days, golden, ramp)
    land = (
        df[df["port_id"].isin(SZ_LAND)]
        .groupby(["date", "direction"], as_index=False)["total"]
        .sum()
        .rename(columns={"total": "land_total"})
    )
    df = df.merge(land, on=["date", "direction"], how="left")
    df["share"] = df["total"] / df["land_total"].replace(0, np.nan)
    df.attrs["ramp"] = ramp
    df.attrs["hk_days"] = hk_days
    df.attrs["cn_days"] = cn_days
    df.attrs["golden"] = golden
    return df


def make_land_frame(panel: pd.DataFrame, hk_days: set, cn_days: set, golden: set, horizon: int = 1) -> pd.DataFrame:
    """One row per date and direction: sum of Shenzhen land ports."""
    from src.features import add_land_features

    cols_first = [
        "rain_mm",
        "temp_c",
        "tc_signal_max",
        "lmc_vehicles_lag1",
        "lmc_vehicle_code_1_lag1",
    ]
    d = panel[panel["port_id"].isin(SZ_LAND)]
    g = d.groupby(["date", "direction"], as_index=False).agg(
        total=("total", "sum"),
        **{c: (c, "first") for c in cols_first},
    )
    return add_land_features(g, hk_days, cn_days, golden, horizon=horizon)


def monthly_crosscheck(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily IMMD sums vs Transport Department table 8.2. Not a model feature."""
    td = pd.read_csv(RAW / "td_table82_passengers_by_control_point_eng.csv", encoding="utf-8-sig")
    td["month"] = pd.to_datetime(td["YR_MTH"].astype(str), format="%Y%m")
    td["direction"] = td["ARRIVAL_DEPART"].map({"AV": "Arrival", "DB": "Departure"})
    code_to_port = {v: k for k, v in TD_MONTHLY_CODE.items()}
    td["port_id"] = td["CONTROL_POINT_CODE"].map(code_to_port)
    td = td.dropna(subset=["port_id"])
    td = td.groupby(["month", "port_id", "direction"], as_index=False)["NO_PAX"].sum()
    daily = panel.copy()
    daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp()
    daily = daily.groupby(["month", "port_id", "direction"], as_index=False)["total"].sum()
    both = td.merge(daily, on=["month", "port_id", "direction"], how="inner")
    both = both[both["month"] <= "2026-09-01"]
    both["abs_pct"] = (both["total"] - both["NO_PAX"]).abs() / both["NO_PAX"].replace(0, np.nan) * 100
    return both.sort_values("abs_pct", ascending=False)


def fetch_shenzhen(dataset_key: str, dest: Path, rows: int = 5000) -> None:
    """Download one Shenzhen open-data set. Requires a free appKey.

    The portal returns errorCode 10009 when appKey is missing. No Shenzhen
    file is in data/raw until this succeeds.
    """
    app_key = os.environ.get("SZ_APP_KEY", "").strip()
    if not app_key:
        raise SystemExit("Set SZ_APP_KEY. Register at https://opendata.sz.gov.cn/ and subscribe to the dataset.")
    dataset_id, _label = SZ_DATASETS[dataset_key]
    url = f"https://opendata.sz.gov.cn/api/{dataset_id}/1/service.xhtml?appKey={app_key}&page=1&rows={rows}"
    with urlopen(url, timeout=60) as resp:
        payload = json.load(resp)
    dest.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
