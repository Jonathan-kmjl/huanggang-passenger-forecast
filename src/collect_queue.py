"""Append one 15-minute queue snapshot. Standard library only.

CSV is the file GitHub Actions can commit. SQLite is the local store.
ponytail: CSV append, not Parquet. Move to Parquet when the git diff hurts.
"""

import csv
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen

from src.ports import QUEUE_RESIDENT_URL, QUEUE_VISITOR_URL

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "raw" / "queue_snapshots.csv"
SQLITE_PATH = ROOT / "data" / "raw" / "queue.sqlite"
HK = timezone(timedelta(hours=8))
FIELDS = ["fetched_at", "port_code", "traveler_group", "direction", "status"]


def fetch(url: str) -> dict:
    with urlopen(url, timeout=30) as resp:
        return json.load(resp)


def rows_from(payload: dict, group: str, fetched_at: str) -> list[dict]:
    rows = []
    for code, item in payload.items():
        for direction, key in (("Arrival", "arrQueue"), ("Departure", "depQueue")):
            rows.append(
                {
                    "fetched_at": fetched_at,
                    "port_code": code,
                    "traveler_group": group,
                    "direction": direction,
                    "status": int(item[key]),
                }
            )
    return rows


def append_csv(rows: list[dict]) -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def append_sqlite(rows: list[dict]) -> None:
    if os.environ.get("WRITE_SQLITE", "1") == "0":
        return
    con = sqlite3.connect(SQLITE_PATH)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS queue_snapshot (
            fetched_at TEXT NOT NULL,
            port_code TEXT NOT NULL,
            traveler_group TEXT NOT NULL,
            direction TEXT NOT NULL,
            status INTEGER NOT NULL,
            PRIMARY KEY (fetched_at, port_code, traveler_group, direction)
        )
        """
    )
    con.executemany(
        """
        INSERT OR REPLACE INTO queue_snapshot
        (fetched_at, port_code, traveler_group, direction, status)
        VALUES (:fetched_at, :port_code, :traveler_group, :direction, :status)
        """,
        rows,
    )
    con.commit()
    con.close()


def main() -> None:
    fetched_at = datetime.now(HK).replace(microsecond=0).isoformat()
    rows = rows_from(fetch(QUEUE_RESIDENT_URL), "resident", fetched_at)
    rows += rows_from(fetch(QUEUE_VISITOR_URL), "visitor", fetched_at)
    append_csv(rows)
    append_sqlite(rows)
    print(f"wrote {len(rows)} rows at {fetched_at}")


if __name__ == "__main__":
    main()
