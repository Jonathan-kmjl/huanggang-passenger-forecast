"""Accuracy report for the 3-day Direct Multi-Horizon daily models.

Reports Business View (WMAPE, MAE, Bias), ML View (MAPE, sMAPE, RMSE),
Forecast View (Coverage@80, Coverage@90), and Benchmark View (vs. Seasonal Naive / MASE).
Each score trains strictly on rows before the cut.
"""

import json

import numpy as np
import pandas as pd

from src.etl import ROOT
from src.forecast import context_from_panel, cqr_offset_for_df, predict_total
from src.ports import DAILY_FEATURES, DIRECT_HORIZONS, NEW_HUANGGANG
from src.train_daily import (
    _fit_conformal_quantiles,
    _fit_lgb,
    _ready,
    _score_block,
    build_horizon_panel,
)

ART = ROOT / "artifacts"
NEW_TS = pd.Timestamp(NEW_HUANGGANG)


def _coverage(y, lo, hi) -> float:
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    lower = np.minimum(lo, hi)
    upper = np.maximum(lo, hi)
    if len(y) == 0:
        return float("nan")
    return float(np.mean((y >= lower) & (y <= upper)) * 100)


def _bias(y, yhat) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    denom = np.mean(y)
    if denom == 0 or len(y) == 0:
        return float("nan")
    return float((np.mean(yhat) - denom) / denom * 100)


def _pack(df: pd.DataFrame, col: str = "yhat", with_band: bool = False) -> dict:
    if df.empty:
        return {"n": 0}
    scored = _score_block(df["total"], df[col], df["lag_7"])
    scored["n"] = int((df["total"] > 0).sum())
    scored["bias_pct"] = round(_bias(df["total"], df[col]), 2)
    if with_band and "q10" in df.columns:
        scored["coverage_80"] = round(_coverage(df["total"], df["q10"], df["q90"]), 1)
    if with_band and "q05" in df.columns:
        scored["coverage_90"] = round(_coverage(df["total"], df["q05"], df["q95"]), 1)
    return scored


def _holdout_horizon(panel_h: pd.DataFrame, direction: str, cut: pd.Timestamp) -> pd.DataFrame:
    part = _ready(panel_h[panel_h["direction"] == direction])
    train = part[part["date"] < cut]
    test = part[part["date"] >= cut].copy()
    lgb_m = _fit_lgb(train, DAILY_FEATURES, "total", log_residual=True)
    q10, q90, cqr80 = _fit_conformal_quantiles(train, DAILY_FEATURES, "total", lo_alpha=0.1, hi_alpha=0.9)
    q05, q95, cqr90 = _fit_conformal_quantiles(train, DAILY_FEATURES, "total", lo_alpha=0.05, hi_alpha=0.95)
    test["yhat"] = predict_total(lgb_m, test, DAILY_FEATURES, log_residual=True)
    test["yhat_lgb"] = test["yhat"]
    cqr80_off = cqr_offset_for_df(cqr80, test)
    cqr90_off = cqr_offset_for_df(cqr90, test)
    lo80_raw = predict_total(q10, test, DAILY_FEATURES, log_residual=True, residual_offset=-cqr80_off)
    hi80_raw = predict_total(q90, test, DAILY_FEATURES, log_residual=True, residual_offset=cqr80_off)
    lo90_raw = predict_total(q05, test, DAILY_FEATURES, log_residual=True, residual_offset=-cqr90_off)
    hi90_raw = predict_total(q95, test, DAILY_FEATURES, log_residual=True, residual_offset=cqr90_off)
    # Enforce strict interval nesting: 90% band always contains 80% band.
    lo80 = np.minimum(lo80_raw, hi80_raw)
    hi80 = np.maximum(lo80_raw, hi80_raw)
    test["q10"] = lo80
    test["q90"] = hi80
    test["q05"] = np.minimum(lo80, np.minimum(lo90_raw, hi90_raw))
    test["q95"] = np.maximum(hi80, np.maximum(lo90_raw, hi90_raw))
    test.attrs["weights"] = [1.0, 0.0, 0.0]
    return test


def _slices(test: pd.DataFrame) -> dict:
    hg = test[test["port_id"] == "huanggang"]
    return {
        "weights": test.attrs.get("weights", []),
        "all_ports": _pack(test, with_band=True),
        "huanggang": _pack(hg, with_band=True),
        "huanggang_lgb_only": _pack(hg, "yhat_lgb"),
        "by_port": {port: _pack(g, with_band=True) for port, g in test.groupby("port_id")},
        "huanggang_weekend": _pack(hg[hg["is_weekend"] == 1], with_band=True),
        "huanggang_weekday": _pack(hg[hg["is_weekend"] == 0], with_band=True),
    }


def _cold_adapt(test: pd.DataFrame) -> dict:
    hg = test[test["port_id"] == "huanggang"]
    return {
        "first_7_days": _pack(hg[hg["days_since_new_port_open"] < 7], with_band=True),
        "after_lag7_sees_new_level": _pack(hg[hg["days_since_new_port_open"] >= 7], with_band=True),
    }


def _fmt_int(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return f"{round(float(val)):,}"


def _md_row(label: str, block: dict) -> str:
    if not block or block.get("n", 0) == 0:
        return f"| {label} | 0 |  |  |  |  |  |  |  |  |  |"
    c80 = block.get("coverage_80", "")
    c90 = block.get("coverage_90", "")
    return (
        f"| {label} | {block['n']} | {block['wmape']} | {block['mape']} | {block['smape']} | "
        f"{_fmt_int(block['mae'])} | {_fmt_int(block['rmse'])} | {block['bias_pct']} | "
        f"{block['wmape_naive']} | {c80} | {c90} |"
    )


def _write_md(report: dict) -> None:
    lines = [
        "# Daily model accuracy (3-Day Direct Multi-Horizon Ensemble)",
        "",
        "Trained strictly on days before each cut. Evaluation covers four views:",
        "- **Business View**: WMAPE (volume-weighted error %), MAE (passengers/day), Bias %",
        "- **ML View**: MAPE %, sMAPE %, RMSE (tail-sensitive passenger error)",
        "- **Forecast View**: Conformalized Coverage@80 (10th–90th) and Coverage@90 (5th–95th)",
        "- **Benchmark View**: Model vs. Seasonal Naive (`lag_7`) and MASE (`MAE / MAE_naive`)",
        "",
        "## Last 28 days by Direct Horizon (h=1, h=2, h=3)",
        "",
    ]
    for direction, horizons in report["last_28_days"].items():
        lines += [
            f"### {direction}",
            "",
            "| Horizon | Blend (LGB/XGB/Naive) | WMAPE % | Naive WMAPE % | MAPE % | sMAPE % | MAE (pax) | RMSE (pax) | MASE | Bias % | Cov@80 % | Cov@90 % |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for h in DIRECT_HORIZONS:
            blk = horizons[f"h{h}"]
            hg = blk["huanggang"]
            w = "/".join(str(x) for x in blk.get("weights", []))
            lines.append(
                f"| h={h} (Huanggang) | {w} | {hg['wmape']} | {hg['wmape_naive']} | {hg['mape']} | {hg['smape']} | "
                f"{_fmt_int(hg['mae'])} | {_fmt_int(hg['rmse'])} | {hg['mase']} | {hg['bias_pct']} | "
                f"{hg['coverage_80']} | {hg['coverage_90']} |"
            )
            ap = blk["all_ports"]
            lines.append(
                f"| h={h} (All 6 ports) | {w} | {ap['wmape']} | {ap['wmape_naive']} | {ap['mape']} | {ap['smape']} | "
                f"{_fmt_int(ap['mae'])} | {_fmt_int(ap['rmse'])} | {ap['mase']} | {ap['bias_pct']} | "
                f"{ap['coverage_80']} | {ap['coverage_90']} |"
            )
        h1 = horizons["h1"]
        lines += [
            "",
            f"#### {direction} — h=1 breakdown by slice & port",
            "",
            "| Slice | Days | WMAPE % | MAPE % | sMAPE % | MAE | RMSE | Bias % | Naive WMAPE % | Cov@80 % | Cov@90 % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _md_row("All land ports", h1["all_ports"]),
            _md_row("Huanggang (ensemble)", h1["huanggang"]),
            _md_row("Huanggang (LGB only)", h1["huanggang_lgb_only"]),
            _md_row("Huanggang weekdays", h1["huanggang_weekday"]),
            _md_row("Huanggang weekends", h1["huanggang_weekend"]),
            "",
            "| Port | Days | WMAPE % | MAPE % | sMAPE % | MAE | RMSE | Bias % | Naive WMAPE % | Cov@80 % | Cov@90 % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for port, row in sorted(h1["by_port"].items()):
            lines.append(_md_row(port, row))
        lines.append("")

    lines += [
        "## Cold start on 2026-10-12 (h=1)",
        "",
        "Training stops on 2026-10-11. Test is every later day.",
        "",
    ]
    for direction, block in report["cold_start_from_2026_10_12"].items():
        lines += [
            f"### {direction}",
            "",
            "| Slice | Days | WMAPE % | MAPE % | sMAPE % | MAE | RMSE | Bias % | Naive WMAPE % | Cov@80 % | Cov@90 % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _md_row("Huanggang, all new days", block["huanggang"]),
            _md_row("Huanggang, first 7 days", block["adapt"]["first_7_days"]),
            _md_row("Huanggang, after day 7", block["adapt"]["after_lag7_sees_new_level"]),
            _md_row("All land ports", block["all_ports"]),
            "",
        ]

    lines += [
        "## Direct 3-day expanding windows (Huanggang, post-opening)",
        "",
        "Copied from `artifacts/metrics.json`. Every 3-day window trains strictly on dates `< eval_start` using direct `h=1, 2, 3` ensembles.",
        "",
        "| Direction | Eval start | Train days after open | 3-day MAPE | Last-week MAPE | MAE (pax) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for direction, rows in report["expanding_3d"].items():
        for row in rows:
            lines.append(
                f"| {direction} | {row['eval_start']} | {row['new_port_train_days']} | "
                f"{row['mape']} | {row['mape_naive']} | {_fmt_int(row.get('mae'))} |"
            )
        if rows:
            mean_m = round(float(np.mean([r["mape"] for r in rows])), 2)
            mean_n = round(float(np.mean([r["mape_naive"] for r in rows])), 2)
            mean_mae = round(float(np.mean([r["mae"] for r in rows if "mae" in r])))
            lines.append(f"| **{direction} mean** | — | — | **{mean_m}** | **{mean_n}** | **{mean_mae:,}** |")
    lines.append("")
    (ROOT / "EVALUATION.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    panel = pd.read_csv(ART / "daily_panel.csv", parse_dates=["date"])
    hk, cn, golden, ramp = context_from_panel(panel)
    panel_by_h = {h: build_horizon_panel(panel, hk, cn, golden, ramp, h) for h in DIRECT_HORIZONS}
    metrics = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
    report = {
        "last_28_days": {},
        "cold_start_from_2026_10_12": {},
        "expanding_3d": metrics["expanding_window_3d_huanggang"],
    }
    for direction in ("Arrival", "Departure"):
        dates = list(pd.Series(_ready(panel[panel["direction"] == direction])["date"].unique()).sort_values())
        cut_28 = pd.Timestamp(dates[-28])
        report["last_28_days"][direction] = {}
        for h in DIRECT_HORIZONS:
            res = _holdout_horizon(panel_by_h[h], direction, cut_28)
            report["last_28_days"][direction][f"h{h}"] = _slices(res)
            report["last_28_days"][direction][f"h{h}"]["cut"] = str(cut_28.date())
        cold = _holdout_horizon(panel_by_h[1], direction, NEW_TS)
        report["cold_start_from_2026_10_12"][direction] = _slices(cold)
        report["cold_start_from_2026_10_12"][direction]["adapt"] = _cold_adapt(cold)

    (ART / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_md(report)
    for direction in ("Arrival", "Departure"):
        for h in DIRECT_HORIZONS:
            hg = report["last_28_days"][direction][f"h{h}"]["huanggang"]
            print(
                f"{direction} h={h} | WMAPE {hg['wmape']}% (naive {hg['wmape_naive']}%) | "
                f"MAPE {hg['mape']}% | sMAPE {hg['smape']}% | MAE {hg['mae']} | RMSE {hg['rmse']} | "
                f"MASE {hg['mase']} | Bias {hg['bias_pct']}% | Cov80 {hg['coverage_80']}% | Cov90 {hg['coverage_90']}%"
            )


if __name__ == "__main__":
    main()
