"""Fetch and cache official HKMA daily HKD/CNY exchange rates locally for audit.

Source: Hong Kong Monetary Authority Open Data API (no key required).
The HKD/CNY exchange rate is a primary macro driver of northbound HK-resident
cross-border travel to Shenzhen.

Run `python -m src.collect_fx` to refresh `data/raw/hkma_fx_daily.json`.
Model training and inference read ONLY from the local cached file.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FX_PATH = RAW / "hkma_fx_daily.json"
HK = timezone(timedelta(hours=8))

HKMA_FX_URL = (
    "https://api.hkma.gov.hk/public/market-data-and-statistics/"
    "monthly-statistical-bulletin/er-ir/er-eeri-daily"
    "?pagesize=2000&sortby=end_of_day&sortorder=desc"
)


def collect_and_cache() -> Path:
    req = Request(HKMA_FX_URL, headers={"User-Agent": "huanggang-ml-demo/1.0"})
    with urlopen(req, timeout=30) as resp:
        payload = json.load(resp)
    records = payload.get("result", {}).get("records", [])
    out = {
        "fetched_at": datetime.now(HK).replace(microsecond=0).isoformat(),
        "source": HKMA_FX_URL,
        "count": len(records),
        "records": records,
    }
    RAW.mkdir(parents=True, exist_ok=True)
    FX_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return FX_PATH


def load_local_fx(path: Path = FX_PATH) -> pd.DataFrame:
    """Load local cached HKMA daily HKD/CNY rate. Returns empty frame if absent."""
    cols = ["date", "cny_hkd"]
    if not path.exists():
        return pd.DataFrame(columns=cols)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return pd.DataFrame(columns=cols)
    records = payload.get("records", payload.get("result", {}).get("records", []))
    rows = []
    for rec in records:
        d = rec.get("end_of_day")
        cny = rec.get("cny")
        if d is None or cny in (None, ""):
            continue
        try:
            rows.append({"date": pd.to_datetime(d), "cny_hkd": float(cny)})
        except (TypeError, ValueError):
            continue
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    # Calendar-fill weekends/bank holidays using the last observed trading day's rate.
    idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(idx).ffill().reset_index().rename(columns={"index": "date"})
    return df


def main() -> None:
    path = collect_and_cache()
    df = load_local_fx(path)
    print(f"cached {len(df)} calendar days of HKMA CNY/HKD FX to {path}")
    if not df.empty:
        print(f"range: {df['date'].min().date()} -> {df['date'].max().date()}, latest cny_hkd={df['cny_hkd'].iloc[-1]:.4f}")


if __name__ == "__main__":
    main()
