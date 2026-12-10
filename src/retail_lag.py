"""Lag correlation: HK-resident departures at Huanggang vs retail sales.

This is not a feature in the forecast. Same-month retail would leak, and the
question is the opposite direction: does northbound traffic lead retail down.
"""

import json

import pandas as pd

from src.etl import RAW, ROOT, build_daily_panel

ART = ROOT / "artifacts"


def load_retail() -> pd.DataFrame:
    payload = json.loads((RAW / "censtatd_table_620-67001_retail_sales.json").read_text(encoding="utf-8"))
    rows = [
        r
        for r in payload["dataSet"]
        if r.get("freq") == "M" and r.get("sv") == "VAL_RS" and r.get("figure") not in ("", None)
    ]
    df = pd.DataFrame(rows)
    df["month"] = pd.to_datetime(df["period"].astype(str), format="%Y%m")
    df["retail_hkd_million"] = pd.to_numeric(df["figure"])
    return df[["month", "retail_hkd_million", "sd_value"]]


def main() -> None:
    panel = build_daily_panel()
    port = panel[(panel["port_id"] == "huanggang") & (panel["direction"] == "Departure")].copy()
    port["month"] = port["date"].dt.to_period("M").dt.to_timestamp()
    monthly = port.groupby("month", as_index=False)["hk_residents"].sum()
    retail = load_retail()
    both = monthly.merge(retail, on="month", how="inner").sort_values("month")
    both = both[both["month"] >= "2023-02-01"]
    rows = []
    for lag in range(0, 4):
        shifted = both["retail_hkd_million"].shift(-lag)
        corr = both["hk_residents"].corr(shifted)
        rows.append({"retail_lag_months": lag, "pearson_r": None if pd.isna(corr) else round(float(corr), 3)})
    out = pd.DataFrame(rows)
    ART.mkdir(parents=True, exist_ok=True)
    out.to_csv(ART / "retail_lag_corr.csv", index=False)
    print(out.to_string(index=False))
    print("Negative r means higher Huanggang HK-resident departures, lower retail sales.")


if __name__ == "__main__":
    main()
