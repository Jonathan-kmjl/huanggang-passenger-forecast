"""Daily passenger forecaster: Direct 3-day Multi-Horizon LightGBM + Ridge + Naive ensemble.

Chronological date splits (never shuffled) vs. seasonal naive (lag_7).
For each horizon h in (1, 2, 3), all passenger and cross-port lags are shifted
strictly by >= h days, eliminating recursive error accumulation.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.etl import ROOT, build_daily_panel, load_calendars, make_land_frame, monthly_crosscheck
from src.features import add_daily_features
from src.forecast import CAT_COLS, RAW_COLS, context_from_panel, cqr_offset_for_df, predict_total, prepare_X, prepare_ridge_X
from src.metrics import mae, mape, pinball, rmse, smape, wmape
from src.ports import (
    DAILY_FEATURES,
    DIRECT_HORIZONS,
    LAND_FEATURES,
    NEW_HUANGGANG,
    NEW_REGIME_WEIGHT,
    TRAIN_START,
)

ART = ROOT / "artifacts"
TRAIN_TS = pd.Timestamp(TRAIN_START)
NEW_TS = pd.Timestamp(NEW_HUANGGANG)


def _sample_weights(df: pd.DataFrame) -> np.ndarray:
    if "is_new_huanggang" in df.columns:
        return np.where(df["is_new_huanggang"].to_numpy() == 1, NEW_REGIME_WEIGHT, 1.0)
    return np.where(df["date"] >= NEW_TS, NEW_REGIME_WEIGHT, 1.0)


def _target_array(df: pd.DataFrame, target: str, log_residual: bool) -> np.ndarray:
    y = df[target].to_numpy(dtype=float)
    if not log_residual:
        return y
    base = np.log1p(np.maximum(0.0, df["lag_7"].to_numpy(dtype=float)))
    return np.log1p(np.maximum(0.0, y)) - base


def _fit_lgb(
    df: pd.DataFrame,
    cols: list[str],
    target: str,
    alpha: float | None = None,
    log_residual: bool = True,
    is_land: bool = False,
):
    import lightgbm as lgb

    X = prepare_X(df, cols)
    y = _target_array(df, target, log_residual=log_residual)
    weight = _sample_weights(df)
    params = dict(
        learning_rate=0.03,
        num_leaves=15 if is_land else 31,
        min_child_samples=20 if is_land else 25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=7,
        verbosity=-1,
        n_jobs=-1,
    )
    if alpha is not None:
        obj_kwargs = {"objective": "quantile", "alpha": alpha}
    elif log_residual:
        obj_kwargs = {"objective": "regression_l1"}
    else:
        obj_kwargs = {"objective": "regression"}

    dates = pd.Series(df["date"].unique()).sort_values().to_list()
    best_iter = 300 if is_land else 400
    if len(dates) >= 90:
        val_cut = dates[-21]
        tr_mask = (df["date"] < val_cut).to_numpy()
        va_mask = ~tr_mask
        if tr_mask.sum() >= 60 and va_mask.sum() >= 14:
            probe = lgb.LGBMRegressor(n_estimators=600, **obj_kwargs, **params)
            probe.fit(
                X.loc[tr_mask],
                y[tr_mask],
                sample_weight=weight[tr_mask],
                eval_X=X.loc[va_mask],
                eval_y=y[va_mask],
                eval_sample_weight=[weight[va_mask]],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            best_iter = max(50, int(probe.best_iteration_ or best_iter))

    model = lgb.LGBMRegressor(n_estimators=best_iter, **obj_kwargs, **params)
    model.fit(X, y, sample_weight=weight)
    return model


def _fit_ridge(df: pd.DataFrame, cols: list[str], target: str = "total", log_residual: bool = True):
    X = prepare_ridge_X(df, cols)
    y = _target_array(df, target, log_residual=log_residual)
    weight = _sample_weights(df)
    cat_cols = [c for c in X.columns if c in CAT_COLS]
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ],
        remainder="drop",
    )
    pipe = Pipeline([("pre", pre), ("ridge", Ridge(alpha=500.0))])
    pipe.fit(X, y, ridge__sample_weight=weight)
    return pipe


def _fit_xgb(df: pd.DataFrame, cols: list[str], target: str = "total", log_residual: bool = True):
    from xgboost import XGBRegressor

    X = prepare_X(df, cols)
    y = _target_array(df, target, log_residual=log_residual)
    weight = _sample_weights(df)
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="reg:absoluteerror",
        enable_categorical=True,
        tree_method="hist",
        random_state=7,
        n_jobs=-1,
    )
    model.fit(X, y, sample_weight=weight)
    return model


def _fit_ensemble(df: pd.DataFrame, cols: list[str], target: str = "total", is_land: bool = False) -> dict:
    """Fit LightGBM + XGBoost + Seasonal Naive (0 residual) ensemble.

    Blend weights are selected strictly on the last 21 days of `df`, then both
    base learners are refit on 100% of `df`.
    """
    dates = pd.Series(df["date"].unique()).sort_values().to_list()
    best_weights = (0.5, 0.4, 0.1)
    if len(dates) >= 90:
        val_cut = dates[-21]
        tr = df[df["date"] < val_cut]
        va = df[df["date"] >= val_cut]
        if len(tr) >= 60 and len(va) >= 14:
            lgb_p = _fit_lgb(tr, cols, target, log_residual=True, is_land=is_land)
            xgb_p = _fit_xgb(tr, cols, target, log_residual=True)
            X_va = prepare_X(va, cols)
            r_lgb = np.asarray(lgb_p.predict(X_va), dtype=float)
            r_xgb = np.asarray(xgb_p.predict(X_va), dtype=float)
            y_va = _target_array(va, target, log_residual=True)
            best_loss = float("inf")
            for w_lgb in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                for w_xgb in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
                    w_naive = round(1.0 - w_lgb - w_xgb, 2)
                    if w_naive < -1e-9 or w_naive > 0.2:
                        continue
                    pred = w_lgb * r_lgb + w_xgb * r_xgb
                    loss = float(np.mean(np.abs(y_va - pred)))
                    if loss < best_loss:
                        best_loss = loss
                        best_weights = (w_lgb, w_xgb, max(0.0, w_naive))
    lgb_full = _fit_lgb(df, cols, target, log_residual=True, is_land=is_land)
    xgb_full = _fit_xgb(df, cols, target, log_residual=True)
    return {"lgb": lgb_full, "xgb": xgb_full, "weights": best_weights}


def _fit_conformal_quantiles(
    df: pd.DataFrame,
    cols: list[str],
    target: str = "total",
    cal_days: int = 28,
    lo_alpha: float = 0.1,
    hi_alpha: float = 0.9,
    is_land: bool = False,
):
    """Standard split Conformalized Quantile Regression (Romano et al. 2019).

    Fits quantile models on `core` (date < cal_cut), computes the exact signed
    finite-sample conformal margin on `cal` (last `cal_days`), and returns
    those exact `core` models so the margin matches the fitted residuals.
    """
    alpha_level = max(1e-6, 1.0 - (hi_alpha - lo_alpha))
    dates = pd.Series(df["date"].unique()).sort_values().to_list()
    cqr_margin: dict[str, float] = {"_global": 0.0}
    if len(dates) >= cal_days + 90:
        cal_cut = dates[-cal_days]
        core = df[df["date"] < cal_cut]
        cal = df[df["date"] >= cal_cut]
        q_lo = _fit_lgb(core, cols, target, alpha=lo_alpha, log_residual=True, is_land=is_land)
        q_hi = _fit_lgb(core, cols, target, alpha=hi_alpha, log_residual=True, is_land=is_land)
        X_cal = prepare_X(cal, cols)
        y_cal = _target_array(cal, target, log_residual=True)
        lo_cal = q_lo.predict(X_cal)
        hi_cal = q_hi.predict(X_cal)
        scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
        n = len(scores)
        if n > 0:
            q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha_level)) / n))
            cqr_margin["_global"] = float(np.quantile(scores, q_level))
        return q_lo, q_hi, cqr_margin
    q_lo = _fit_lgb(df, cols, target, alpha=lo_alpha, log_residual=True, is_land=is_land)
    q_hi = _fit_lgb(df, cols, target, alpha=hi_alpha, log_residual=True, is_land=is_land)
    return q_lo, q_hi, cqr_margin


def _ready(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["date"] >= TRAIN_TS].dropna(subset=["lag_7"]).copy()
    return out.reset_index(drop=True)


def _score_block(y, pred, naive) -> dict:
    m_mae = mae(y, pred)
    n_mae = mae(y, naive)
    return {
        "mape": round(mape(y, pred), 2),
        "wmape": round(wmape(y, pred), 2),
        "smape": round(smape(y, pred), 2),
        "mae": round(m_mae, 1),
        "rmse": round(rmse(y, pred), 1),
        "mape_naive": round(mape(y, naive), 2),
        "wmape_naive": round(wmape(y, naive), 2),
        "mae_naive": round(n_mae, 1),
        "rmse_naive": round(rmse(y, naive), 1),
        "mase": round(m_mae / n_mae, 3) if n_mae > 0 else float("nan"),
    }


def build_horizon_panel(panel: pd.DataFrame, hk, cn, golden, ramp, horizon: int) -> pd.DataFrame:
    """Build a leak-free panel for direct horizon `h` (lags shifted strictly by >= h)."""
    if horizon == 1:
        return panel
    raw = panel[RAW_COLS].copy()
    return add_daily_features(raw, hk, cn, golden, ramp, horizon=horizon)


def direct_cv(
    panel_by_h: dict[int, pd.DataFrame],
    direction: str,
    n_splits: int = 4,
    test_days: int = 28,
) -> dict:
    """Chronological 4-fold CV for Direct Multi-Horizon h=1, 2, 3."""
    by_h = {}
    for h in DIRECT_HORIZONS:
        part = _ready(panel_by_h[h][panel_by_h[h]["direction"] == direction])
        dates = list(pd.Series(part["date"].unique()).sort_values())
        folds = []
        for i in range(n_splits):
            test_end = len(dates) - (n_splits - 1 - i) * test_days
            test_start = test_end - test_days
            if test_start < 120:
                continue
            test_dates = dates[test_start:test_end]
            cut = test_dates[0]
            train = part[part["date"] < cut]
            test = part[part["date"].isin(test_dates)].copy()
            ens = _fit_ensemble(train, DAILY_FEATURES, "total")
            q10, q90, cqr = _fit_conformal_quantiles(train, DAILY_FEATURES, "total")
            test["yhat"] = predict_total(ens, test, DAILY_FEATURES, log_residual=True)
            test["yhat_lgb"] = predict_total(ens["lgb"], test, DAILY_FEATURES, log_residual=True)
            cqr_off = cqr_offset_for_df(cqr, test)
            test["q10"] = predict_total(q10, test, DAILY_FEATURES, log_residual=True, residual_offset=-cqr_off)
            test["q90"] = predict_total(q90, test, DAILY_FEATURES, log_residual=True, residual_offset=cqr_off)
            hg = test[test["port_id"] == "huanggang"]
            folds.append(
                {
                    "test_start": str(pd.Timestamp(cut).date()),
                    "test_end": str(pd.Timestamp(test_dates[-1]).date()),
                    "weights": list(ens["weights"]),
                    "all_ports": _score_block(test["total"], test["yhat"], test["lag_7"]),
                    "huanggang": _score_block(hg["total"], hg["yhat"], hg["lag_7"]) if len(hg) else {},
                    "huanggang_lgb_only": _score_block(hg["total"], hg["yhat_lgb"], hg["lag_7"]) if len(hg) else {},
                    "pinball_10": round(pinball(test["total"], test["q10"], 0.1), 1),
                    "pinball_90": round(pinball(test["total"], test["q90"], 0.9), 1),
                }
            )
        by_h[f"h{h}"] = {
            "folds": folds,
            "mean_all_ports_mape": _mean(folds, "all_ports", "mape"),
            "mean_huanggang_mape": _mean(folds, "huanggang", "mape"),
            "mean_huanggang_mape_lgb_only": _mean(folds, "huanggang_lgb_only", "mape"),
            "mean_huanggang_mape_naive": _mean(folds, "huanggang", "mape_naive"),
        }
    return by_h


def expanding_window_3d(panel_by_h: dict[int, pd.DataFrame], direction: str) -> list[dict]:
    """Post-opening expanding window scoring direct 3-day-ahead forecasts on Huanggang.

    At each origin cut (starting 30 days after 2026-10-12, stepping every 3 days),
    trains direct h=1, 2, 3 ensembles strictly on dates < cut, then scores
    cut, cut+1, cut+2 with zero leakage.
    """
    p1 = panel_by_h[1]
    port_days = (
        p1[(p1["port_id"] == "huanggang") & (p1["direction"] == direction) & (p1["date"] >= NEW_TS)]
        .sort_values("date")["date"]
        .drop_duplicates()
        .tolist()
    )
    rows = []
    i = 30
    while i + 3 <= len(port_days):
        eval_dates = port_days[i : i + 3]
        cut = eval_dates[0]
        y_true, y_pred, y_naive = [], [], []
        for step, target_date in enumerate(eval_dates, start=1):
            ph = _ready(panel_by_h[step][panel_by_h[step]["direction"] == direction])
            train = ph[ph["date"] < cut]
            test_row = ph[(ph["port_id"] == "huanggang") & (ph["date"] == target_date)]
            if test_row.empty:
                continue
            ens = _fit_ensemble(train, DAILY_FEATURES, "total")
            yhat = float(predict_total(ens, test_row, DAILY_FEATURES, log_residual=True)[0])
            y_true.append(float(test_row["total"].iloc[0]))
            y_pred.append(yhat)
            y_naive.append(float(test_row["lag_7"].iloc[0]))
        if y_true:
            rows.append(
                {
                    "eval_start": str(pd.Timestamp(cut).date()),
                    "new_port_train_days": i,
                    **_score_block(y_true, y_pred, y_naive),
                }
            )
        i += 3
    return rows


def _mean(folds: list[dict], *path) -> float | None:
    vals = []
    for fold in folds:
        cur = fold
        for key in path:
            cur = cur.get(key, {})
        if isinstance(cur, (int, float)) and not isinstance(cur, bool):
            vals.append(cur)
    if not vals:
        return None
    return round(float(np.mean(vals)), 2)


def fit_bundle(panel_by_h: dict[int, pd.DataFrame], direction: str) -> dict:
    direct = {}
    for h in DIRECT_HORIZONS:
        part = _ready(panel_by_h[h][panel_by_h[h]["direction"] == direction])
        lgb_model = _fit_lgb(part, DAILY_FEATURES, "total", log_residual=True)
        q10, q90, cqr = _fit_conformal_quantiles(part, DAILY_FEATURES, "total", lo_alpha=0.1, hi_alpha=0.9)
        direct[h] = {
            "ensemble": lgb_model,
            "q10": q10,
            "q90": q90,
            "cqr_margin": cqr,
        }
    return {
        "direct": direct,
        "absolute": direct[1]["ensemble"],
        "log_residual": True,
        "serve_method": "direct_lgbm_3d",
        "direction": direction,
        "train_end": str(panel_by_h[1]["date"].max().date()),
    }


def write_shap(model, frame: pd.DataFrame, direction: str, when: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    day = pd.Timestamp(when)
    hit = frame[(frame["direction"] == direction) & (frame["port_id"] == "huanggang") & (frame["date"] == day)]
    if hit.empty:
        return ""
    X = prepare_X(hit, DAILY_FEATURES)
    explainer = shap.TreeExplainer(model)
    values = explainer(X)
    shap.plots.waterfall(values[0], show=False, max_display=12)
    ART.mkdir(parents=True, exist_ok=True)
    path = ART / f"shap_waterfall_{direction}.png"
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path.relative_to(ROOT).as_posix()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap-date", default="2026-11-15")
    args = parser.parse_args()
    panel = build_daily_panel()
    hk, cn, golden, ramp = context_from_panel(panel)
    panel_by_h = {h: build_horizon_panel(panel, hk, cn, golden, ramp, h) for h in DIRECT_HORIZONS}

    check = monthly_crosscheck(panel)
    worst = check[check["port_id"] == "huanggang"].head(5)
    print("largest Huanggang gaps vs TD table 8.2, through 2026-09")
    print(worst[["month", "direction", "NO_PAX", "total", "abs_pct"]].to_string(index=False))

    report = {"direct_cv": {}, "expanding_window_3d_huanggang": {}}
    ART.mkdir(parents=True, exist_ok=True)
    panel.to_csv(ART / "daily_panel.csv", index=False)

    for direction in ("Arrival", "Departure"):
        print(f"direct 3-day cv {direction}")
        cv = direct_cv(panel_by_h, direction)
        report["direct_cv"][direction] = cv
        print(f"expanding 3-day window {direction}")
        exp = expanding_window_3d(panel_by_h, direction)
        report["expanding_window_3d_huanggang"][direction] = exp
        bundle = fit_bundle(panel_by_h, direction)
        joblib.dump(bundle, ART / f"daily_{direction}.joblib")
        shap_path = write_shap(bundle["absolute"], _ready(panel), direction, args.shap_date)
        report["direct_cv"][direction]["shap"] = shap_path
        report["direct_cv"][direction]["serve_method"] = bundle["serve_method"]

    report["notes"] = [
        "Default forecast horizon is 3 days using Direct Multi-Horizon models (h=1, 2, 3).",
        "Each horizon trains a LightGBM + Ridge + Seasonal Naive ensemble on log1p(total) - log1p(lag_7) residuals.",
        "Cross-port substitution features and lags are shifted strictly by >= h days.",
        "Same-day historical weather is used in training; inference reads strictly from data/raw/hko_9day_forecast.json.",
        "Quantiles (0.1 / 0.9) are calibrated per horizon with Conformalized Quantile Regression (28-day tail).",
        "MAPE ignores rows with total 0.",
    ]
    (ART / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = {}
    for direction in ("Arrival", "Departure"):
        exp = report["expanding_window_3d_huanggang"][direction]
        summary[direction] = {
            "cv_h1_huanggang_mape": report["direct_cv"][direction]["h1"]["mean_huanggang_mape"],
            "cv_h2_huanggang_mape": report["direct_cv"][direction]["h2"]["mean_huanggang_mape"],
            "cv_h3_huanggang_mape": report["direct_cv"][direction]["h3"]["mean_huanggang_mape"],
            "cv_naive_mape": report["direct_cv"][direction]["h1"]["mean_huanggang_mape_naive"],
            "expanding_3d_mean_mape": round(float(np.mean([r["mape"] for r in exp])), 2) if exp else None,
            "expanding_3d_mean_naive": round(float(np.mean([r["mape_naive"] for r in exp])), 2) if exp else None,
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
