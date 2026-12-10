"""Fetch and cache Hong Kong Observatory 9-day weather forecast locally for audit.

Model inference reads ONLY from data/raw/hko_9day_forecast.json (never makes live
network calls during prediction). Run `python -m src.collect_weather` to refresh
the local snapshot and append to data/raw/hko_9day_forecast_history.jsonl.
"""

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FORECAST_PATH = RAW / "hko_9day_forecast.json"
HISTORY_PATH = RAW / "hko_9day_forecast_history.jsonl"

HKO_FND_URL = "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=fnd&lang=en"
HKO_WARNSUM_URL = "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=warnsum&lang=en"
HK = timezone(timedelta(hours=8))

# Conservative mapping from HKO Probability of Significant Rain (PSR) to mm proxy.
PSR_TO_RAIN_MM = {
    "low": 0.0,
    "medium low": 2.0,
    "medium": 8.0,
    "medium high": 20.0,
    "high": 40.0,
}


def _fetch_json(url: str) -> dict:
    with urlopen(url, timeout=30) as resp:
        return json.load(resp)


def _parse_tc_signal(warnsum: dict) -> float:
    """Extract active tropical cyclone signal number from HKO warnsum payload."""
    if not isinstance(warnsum, dict):
        return 0.0
    tc = warnsum.get("WTC")
    if not isinstance(tc, dict):
        return 0.0
    text = f"{tc.get('code', '')} {tc.get('type', '')}"
    match = re.search(r"(\d+)", text)
    return float(match.group(1)) if match else 1.0


def collect_and_cache() -> Path:
    """Download HKO 9-day forecast + warning summary and save locally for audit."""
    fetched_at = datetime.now(HK).replace(microsecond=0).isoformat()
    fnd = _fetch_json(HKO_FND_URL)
    try:
        warnsum = _fetch_json(HKO_WARNSUM_URL)
    except Exception:
        warnsum = {}
    record = {"fetched_at": fetched_at, "fnd": fnd, "warnsum": warnsum}
    RAW.mkdir(parents=True, exist_ok=True)
    FORECAST_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    with HISTORY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return FORECAST_PATH


def load_local_weather_forecast(path: Path = FORECAST_PATH) -> pd.DataFrame:
    """Parse local cached HKO 9-day forecast into daily weather features.

    Returns an empty DataFrame if no local forecast snapshot exists.
    """
    cols = ["date", "temp_c", "rain_mm", "tc_signal_max"]
    if not path.exists():
        return pd.DataFrame(columns=cols)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return pd.DataFrame(columns=cols)
    fnd = payload.get("fnd", payload)
    warnsum = payload.get("warnsum", {})
    tc_today = _parse_tc_signal(warnsum)
    items = fnd.get("weatherForecast", [])
    rows = []
    for idx, item in enumerate(items):
        d_str = item.get("forecastDate")
        if not d_str:
            continue
        dt = pd.to_datetime(d_str, format="%Y%m%d", errors="coerce")
        if pd.isna(dt):
            continue
        tmin = item.get("forecastMintemp", {}).get("value")
        tmax = item.get("forecastMaxtemp", {}).get("value")
        temp_c = float((float(tmin) + float(tmax)) / 2.0) if (tmin is not None and tmax is not None) else np.nan
        psr = str(item.get("PSR", "")).strip().lower()
        rain_mm = PSR_TO_RAIN_MM.get(psr, np.nan)
        rows.append(
            {
                "date": dt,
                "temp_c": temp_c,
                "rain_mm": rain_mm,
                "tc_signal_max": tc_today if idx == 0 else 0.0,
            }
        )
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)


def main() -> None:
    path = collect_and_cache()
    df = load_local_weather_forecast(path)
    print(f"cached {len(df)} forecast days to {path}")
    if not df.empty:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
