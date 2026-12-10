"""Optional Colab baseline. Do not put these packages in requirements.txt.

Local machine: 64 GB RAM, 8 GB VRAM. The daily model is LightGBM on CPU.
Chronos-Bolt small is the zero-shot model that fits in 8 GB.
TimesFM is attempted second and skipped if the import or the GPU runs out of memory.

Run after src.train_daily so artifacts/daily_panel.csv and artifacts/metrics.json exist.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "artifacts" / "daily_panel.csv"
HORIZON = 7
CONTEXT = 120


def series(port_id: str = "huanggang", direction: str = "Departure") -> pd.Series:
    df = pd.read_csv(PANEL, parse_dates=["date"])
    hit = df[(df["port_id"] == port_id) & (df["direction"] == direction)].sort_values("date")
    return hit.set_index("date")["total"].astype(float)


def mape(y, yhat) -> float:
    import numpy as np

    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = y > 0
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100)


def chronos_mape(values: pd.Series) -> float:
    import torch
    from chronos import BaseChronosPipeline

    y = values.iloc[-(CONTEXT + HORIZON) : -HORIZON]
    actual = values.iloc[-HORIZON:]
    pipeline = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="auto")
    forecast = pipeline.predict(torch.tensor(y.to_numpy()), prediction_length=HORIZON)
    # forecast shape: (1, n_quantiles, horizon). Take the median quantile.
    mid = forecast[0, forecast.shape[1] // 2].detach().cpu().numpy()
    return mape(actual.to_numpy(), mid)


def timesfm_mape(values: pd.Series) -> float:
    import timesfm

    y = values.iloc[-(CONTEXT + HORIZON) : -HORIZON]
    actual = values.iloc[-HORIZON:]
    model = timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(backend="gpu", per_core_batch_size=1, horizon_len=HORIZON, context_len=CONTEXT),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"),
    )
    point, _quant = model.forecast([y.to_numpy()], freq=[0])
    return mape(actual.to_numpy(), point[0])


def prophet_mape(values: pd.Series) -> float:
    from prophet import Prophet

    train = values.iloc[:-HORIZON].rename("y").rename_axis("ds").reset_index()
    model = Prophet(weekly_seasonality=True, yearly_seasonality=True)
    model.fit(train)
    future = model.make_future_dataframe(periods=HORIZON, freq="D")
    pred = model.predict(future).tail(HORIZON)["yhat"]
    return mape(values.iloc[-HORIZON:].to_numpy(), pred.to_numpy())


def main() -> None:
    if not PANEL.exists():
        raise SystemExit("Run python -m src.train_daily first.")
    values = series()
    scores = {}
    for name, fn in (("chronos_bolt_small", chronos_mape), ("timesfm", timesfm_mape), ("prophet", prophet_mape)):
        try:
            scores[name] = round(fn(values), 2)
        except Exception as exc:
            scores[name] = f"skipped: {type(exc).__name__}: {exc}"
    print(scores)
    print("Compare these 7-day MAPEs with artifacts/metrics.json expanding_window_huanggang.")
    print("The LightGBM number is a different window. Say so in the write-up.")


if __name__ == "__main__":
    main()
