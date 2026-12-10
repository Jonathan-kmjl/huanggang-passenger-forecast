"""Optional. Not run during setup.

HKO publishes the lunar conversion one date at a time. There is no yearly file.
The models use the holidays package instead. Run this only if you want the
official lunar strings beside the holiday flags.
"""

import csv
import json
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "hko_lunar_calendar.csv"
START = date(2021, 1, 1)
END = date(2027, 12, 31)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "lunar_year", "lunar_date"])
        d = START
        while d <= END:
            url = f"https://data.weather.gov.hk/weatherAPI/opendata/lunardate.php?date={d.isoformat()}"
            with urlopen(url, timeout=30) as resp:
                payload = json.load(resp)
            writer.writerow([d.isoformat(), payload.get("LunarYear", ""), payload.get("LunarDate", "")])
            d += timedelta(days=1)
            time.sleep(0.2)
    print(OUT)


if __name__ == "__main__":
    main()
