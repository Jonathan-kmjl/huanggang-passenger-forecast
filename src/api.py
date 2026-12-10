"""FastAPI serving. Live queue status works before any model is trained."""

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.etl import ROOT, load_calendars
from src.features import queue_feature_row
from src.forecast import context_from_panel, forecast_port, prepare_X
from src.ports import COMPARE_PORTS, DEFAULT_HORIZON, PORT_ATTR, QUEUE_FEATURES, QUEUE_TO_PORT, STATUS

ART = ROOT / "artifacts"
DASH = ROOT / "dashboard" / "index.html"
HK = timezone(timedelta(hours=8))
PORT_CODE = {v: k for k, v in QUEUE_TO_PORT.items() if k != "LMC"}
LABEL = {
    "huanggang": "Huanggang (Lok Ma Chau)",
    "futian": "Futian (Lok Ma Chau Spur Line)",
    "shenzhen_bay": "Shenzhen Bay",
    "lo_wu": "Lo Wu",
    "heung_yuen_wai": "Heung Yuen Wai (Liantang)",
}

app = FastAPI(title="Huanggang passenger demo")


class DailyQuery(BaseModel):
    direction: str = Field(pattern="^(Arrival|Departure)$")
    days: int = Field(DEFAULT_HORIZON, ge=1, le=14)
    port_id: str = "huanggang"


class Point(BaseModel):
    date: str
    yhat: float
    yhat_absolute: float
    yhat_low: float
    yhat_high: float


class ForecastResponse(BaseModel):
    port_id: str
    direction: str
    method: str
    band_source: str
    points: list[Point]


class CongestionQuery(BaseModel):
    port_id: str
    direction: str = Field(pattern="^(Arrival|Departure)$")
    traveler_group: str = Field(pattern="^(resident|visitor)$")
    at: datetime


class CongestionResponse(BaseModel):
    port_id: str
    status: int
    label: str
    probabilities: dict[str, float]


class Slot(BaseModel):
    at: str
    port_id: str
    score: float


class RecommendResponse(BaseModel):
    best_port: str
    best_time: str
    reason: str
    bar: list[Slot]


def _hk_now() -> datetime:
    return datetime.now(HK).replace(tzinfo=None, microsecond=0)


@lru_cache(maxsize=1)
def _calendars():
    return load_calendars()


@lru_cache(maxsize=2)
def _panel_cached(mtime: float) -> pd.DataFrame:
    return pd.read_csv(ART / "daily_panel.csv", parse_dates=["date"])


@lru_cache(maxsize=2)
def _context_cached(mtime: float):
    return context_from_panel(_panel_cached(mtime))


def _panel() -> tuple[pd.DataFrame, tuple]:
    path = ART / "daily_panel.csv"
    if not path.exists():
        raise HTTPException(503, "No daily model yet. Run python -m src.train_daily")
    mtime = path.stat().st_mtime
    return _panel_cached(mtime), _context_cached(mtime)


@lru_cache(maxsize=4)
def _daily_bundle_cached(direction: str, mtime: float) -> dict:
    return joblib.load(ART / f"daily_{direction}.joblib")


def _daily_bundle(direction: str) -> dict:
    path = ART / f"daily_{direction}.joblib"
    if not path.exists():
        raise HTTPException(503, "No daily model yet. Run python -m src.train_daily")
    return _daily_bundle_cached(direction, path.stat().st_mtime)


@lru_cache(maxsize=2)
def _queue_bundle_cached(mtime: float):
    return joblib.load(ART / "queue_model.joblib")


def _queue_bundle():
    path = ART / "queue_model.joblib"
    if not path.exists():
        return None
    return _queue_bundle_cached(path.stat().st_mtime)


def _run_forecast(q: DailyQuery) -> ForecastResponse:
    if q.port_id not in PORT_ATTR:
        raise HTTPException(400, "Unknown port_id")
    panel, context = _panel()
    bundle = _daily_bundle(q.direction)
    points = forecast_port(panel, bundle, q.direction, q.port_id, q.days, context=context)
    method = bundle.get("serve_method", "absolute")
    return ForecastResponse(
        port_id=q.port_id,
        direction=q.direction,
        method=f"log_residual_{method}" if bundle.get("log_residual") else method,
        band_source="conformalized 0.1/0.9 quantiles anchored on point forecast",
        points=[Point(**p) for p in points],
    )


@app.post("/forecast/daily", response_model=ForecastResponse)
def forecast_daily(q: DailyQuery) -> ForecastResponse:
    return _run_forecast(q)


@app.get("/forecast/daily", response_model=ForecastResponse)
def forecast_daily_get(
    direction: str = Query("Departure", pattern="^(Arrival|Departure)$"),
    days: int = Query(DEFAULT_HORIZON, ge=1, le=14),
    port_id: str = "huanggang",
) -> ForecastResponse:
    return _run_forecast(DailyQuery(direction=direction, days=days, port_id=port_id))


@app.get("/live/status")
def live_status() -> dict:
    from src.collect_queue import fetch
    from src.ports import QUEUE_RESIDENT_URL, QUEUE_VISITOR_URL

    try:
        resident = fetch(QUEUE_RESIDENT_URL)
        visitor = fetch(QUEUE_VISITOR_URL)
    except Exception as exc:
        raise HTTPException(502, f"Queue feed failed: {exc}") from exc
    ports = []
    for code, port_id in QUEUE_TO_PORT.items():
        if code == "LMC" or code not in resident or code not in visitor:
            continue
        ports.append(
            {
                "port_code": code,
                "port_id": port_id,
                "name": LABEL.get(port_id, port_id),
                "resident_arrival": resident[code]["arrQueue"],
                "resident_departure": resident[code]["depQueue"],
                "visitor_arrival": visitor[code]["arrQueue"],
                "visitor_departure": visitor[code]["depQueue"],
                "resident_arrival_label": STATUS.get(resident[code]["arrQueue"], "Unknown"),
                "resident_departure_label": STATUS.get(resident[code]["depQueue"], "Unknown"),
                "visitor_arrival_label": STATUS.get(visitor[code]["arrQueue"], "Unknown"),
                "visitor_departure_label": STATUS.get(visitor[code]["depQueue"], "Unknown"),
            }
        )
    return {"fetched_at": datetime.now(HK).isoformat(timespec="seconds"), "ports": ports}


@lru_cache(maxsize=2)
def _snapshots_cached(mtime: float) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "raw" / "queue_snapshots.csv")
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], errors="coerce")
    return df


def _latest_lag(port_id: str, group: str, direction: str, target_at: datetime, max_age_minutes: int = 30):
    path = ROOT / "data" / "raw" / "queue_snapshots.csv"
    if not path.exists():
        return None
    code = "HGP" if port_id == "huanggang" else PORT_CODE.get(port_id)
    if code is None:
        return None
    df = _snapshots_cached(path.stat().st_mtime)
    hit = df[(df["port_code"] == code) & (df["traveler_group"] == group) & (df["direction"] == direction)]
    if hit.empty:
        return None
    last = hit.iloc[-1]
    ts = last["fetched_at"]
    if pd.isna(ts):
        return None
    last_dt = ts.to_pydatetime().astimezone(HK).replace(tzinfo=None) if ts.tzinfo else ts.to_pydatetime()
    age_min = abs((target_at - last_dt).total_seconds()) / 60.0
    if age_min > max_age_minutes:
        return None
    return float(last["status"])


def _predict_status(q: CongestionQuery, bundle=None) -> CongestionResponse:
    bundle = bundle if bundle is not None else _queue_bundle()
    if bundle is None:
        raise HTTPException(503, "No congestion model yet. Collect snapshots, then run python -m src.train_queue")
    hk, cn, _golden = _calendars()
    at = q.at.astimezone(HK).replace(tzinfo=None) if q.at.tzinfo else q.at
    lag = _latest_lag(q.port_id, q.traveler_group, q.direction, at)
    row = queue_feature_row(at, q.port_id, q.traveler_group, q.direction, float("nan") if lag is None else lag, hk, cn)
    frame = pd.DataFrame([row])
    model = bundle["model"]
    X = prepare_X(frame, QUEUE_FEATURES)
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    return CongestionResponse(
        port_id=q.port_id,
        status=pred,
        label=STATUS.get(pred, str(pred)),
        probabilities={str(c): round(float(p), 4) for c, p in zip(model.classes_, proba)},
    )


@app.post("/predict/congestion", response_model=CongestionResponse)
def predict_congestion(q: CongestionQuery) -> CongestionResponse:
    return _predict_status(q)


def _heuristic(port_id: str, at: datetime) -> float | None:
    attr = PORT_ATTR[port_id]
    minutes = at.hour * 60 + at.minute
    if minutes < attr["open_min"] or minutes >= attr["close_min"]:
        return None
    score = 0.0
    if port_id == "huanggang" and (at.hour >= 23 or at.hour < 2):
        score += 3
    if at.weekday() in (4, 6) and 17 <= at.hour <= 21:
        score += 2
    if at.weekday() == 5 and 11 <= at.hour <= 20:
        score += 1
    return score


@app.get("/recommend/cross", response_model=RecommendResponse)
def recommend(
    direction: str = Query("Departure", pattern="^(Arrival|Departure)$"),
    traveler_group: str = Query("resident", pattern="^(resident|visitor)$"),
) -> RecommendResponse:
    start = _hk_now().replace(minute=0, second=0, microsecond=0)
    bundle = _queue_bundle()
    slots = []
    for step in range(24):
        at = start + timedelta(hours=step)
        for port_id in COMPARE_PORTS:
            if bundle is None:
                score = _heuristic(port_id, at)
                if score is None:
                    continue
            else:
                try:
                    pred = _predict_status(
                        CongestionQuery(port_id=port_id, direction=direction, traveler_group=traveler_group, at=at),
                        bundle=bundle,
                    )
                except HTTPException:
                    continue
                score = float(pred.status)
            slots.append(Slot(at=at.strftime("%Y-%m-%d %H:%M"), port_id=port_id, score=score))
    if not slots:
        raise HTTPException(503, "No open slot in the next 24 hours")
    best = min(slots, key=lambda s: (s.score, s.at))
    reason = (
        "Lowest predicted class. 0 Normal, 1 Busy, 2 Very Busy."
        if bundle is not None
        else "No queue model yet. Bar prefers daytime and avoids the 23:00-02:00 Huanggang spillover and Friday or Sunday evening."
    )
    bar = [s for s in slots if s.port_id == best.port_id]
    return RecommendResponse(best_port=best.port_id, best_time=best.at, reason=reason, bar=bar)


@app.get("/model/info")
def model_info() -> dict:
    """Expose active model metadata, local audit datasets, and queue-model readiness."""
    from src.collect_fx import load_local_fx
    from src.collect_weather import load_local_weather_forecast
    from src.train_queue import MIN_ROWS

    daily = {}
    for d in ("Arrival", "Departure"):
        path = ART / f"daily_{d}.joblib"
        if path.exists():
            b = _daily_bundle(d)
            daily[d] = {
                "method": b.get("serve_method", "unknown"),
                "train_end": b.get("train_end"),
                "direct_horizons": sorted(int(k) for k in b.get("direct", {}).keys()),
                "log_residual": bool(b.get("log_residual", False)),
            }
    wf = load_local_weather_forecast()
    fx = load_local_fx()
    q_path = ROOT / "data" / "raw" / "queue_snapshots.csv"
    q_rows = len(_snapshots_cached(q_path.stat().st_mtime)) if q_path.exists() else 0
    return {
        "daily_models": daily,
        "local_weather_forecast_days": len(wf),
        "local_weather_range": (
            [str(wf["date"].min().date()), str(wf["date"].max().date())] if not wf.empty else []
        ),
        "local_fx_days": len(fx),
        "local_fx_range": [str(fx["date"].min().date()), str(fx["date"].max().date())] if not fx.empty else [],
        "queue_model_ready": _queue_bundle() is not None,
        "queue_snapshots_collected": q_rows,
        "queue_snapshots_required": MIN_ROWS,
    }


@app.get("/")
def index():
    return FileResponse(DASH)
