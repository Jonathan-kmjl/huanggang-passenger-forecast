"""Out-of-sample model explainability & stress testing for the 3-day LightGBM model.

Generates:
  1. Global SHAP summary (mean |SHAP| + beeswarm plots on the 28-day holdout)
  2. Holdout Permutation Importance (ΔWMAPE when shuffling each feature 10x)
     alongside LightGBM Gain Importance
  3. Domain Sensitivity Analysis (what-if stress tests: typhoon T3/T8, heavy rain,
     HK holiday / eve / long-weekend return, CN Golden Week, sister-port surge, FX shock)

Writes `artifacts/explainability.json`, `EXPLAINABILITY.md`, and
`artifacts/shap_summary_{Arrival,Departure}.png`.
"""

import json

import numpy as np
import pandas as pd

from src.etl import ROOT
from src.forecast import predict_total, prepare_X
from src.metrics import wmape
from src.ports import DAILY_FEATURES
from src.train_daily import _fit_lgb, _ready

ART = ROOT / "artifacts"


def _global_shap(model, test: pd.DataFrame, direction: str) -> tuple[list[dict], str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    X = prepare_X(test, DAILY_FEATURES)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    mean_abs = np.mean(np.abs(sv), axis=0)
    top = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 5)} for f, v in zip(DAILY_FEATURES, mean_abs)],
        key=lambda r: r["mean_abs_shap"],
        reverse=True,
    )
    ART.mkdir(parents=True, exist_ok=True)
    plot_path = ART / f"shap_summary_{direction}.png"
    plt.figure(figsize=(8, 5.5))
    shap.summary_plot(sv, X, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches="tight", dpi=140)
    plt.close()
    return top[:15], plot_path.relative_to(ROOT).as_posix()


def _permutation_importance(
    model, test: pd.DataFrame, n_repeats: int = 10, seed: int = 7
) -> list[dict]:
    """Out-of-sample ΔWMAPE (percentage points) when permuting each feature."""
    rng = np.random.default_rng(seed)
    y = test["total"].to_numpy(dtype=float)
    base_pred = predict_total(model, test, DAILY_FEATURES, log_residual=True)
    base_wmape = wmape(y, base_pred)

    gains = model.booster_.feature_importance(importance_type="gain")
    gain_total = float(np.sum(gains)) or 1.0
    gain_pct = {f: round(float(g) / gain_total * 100.0, 2) for f, g in zip(DAILY_FEATURES, gains)}

    rows = []
    for col in DAILY_FEATURES:
        deltas = []
        vals = test[col].to_numpy().copy()
        for _ in range(n_repeats):
            perm = test.copy()
            perm[col] = rng.permutation(vals)
            # Keep lag_7 base fixed to true lag_7 when permuting model input feature `lag_7`
            # so we measure the tree's reliance on the feature, not the residual anchor.
            X_perm = prepare_X(perm, DAILY_FEATURES)
            raw = np.asarray(model.predict(X_perm), dtype=float)
            base_log = np.log1p(np.maximum(0.0, test["lag_7"].to_numpy(dtype=float)))
            pred = np.maximum(0.0, np.expm1(base_log + raw))
            deltas.append(wmape(y, pred) - base_wmape)
        rows.append(
            {
                "feature": col,
                "delta_wmape_pp": round(float(np.mean(deltas)), 4),
                "delta_wmape_std": round(float(np.std(deltas)), 4),
                "lgb_gain_pct": gain_pct[col],
            }
        )
    rows.sort(key=lambda r: r["delta_wmape_pp"], reverse=True)
    return rows


def _sensitivity_analysis(model, test: pd.DataFrame) -> list[dict]:
    """Domain what-if stress tests on recent post-opening Huanggang weekdays."""
    hg = test[(test["port_id"] == "huanggang") & (test["is_weekend"] == 0)].copy()
    if hg.empty:
        hg = test[test["port_id"] == "huanggang"].copy()
    # Normalize baseline to calm weather / non-holiday so shocks are apples-to-apples.
    base_df = hg.copy()
    base_df["tc_signal_max"] = 0.0
    base_df["rain_mm"] = 0.0
    base_df["is_hk_holiday"] = 0
    base_df["is_hk_holiday_eve"] = 0
    base_df["is_cn_golden_week"] = 0
    base_df["is_hk_long_weekend_last_day"] = 0
    base_pred = float(np.mean(predict_total(model, base_df, DAILY_FEATURES, log_residual=True)))

    scenarios = [
        ("Typhoon Signal No. 8 (tc_signal_max: 0 -> 8)", lambda d: d.assign(tc_signal_max=8.0)),
        ("Typhoon Signal No. 3 (tc_signal_max: 0 -> 3)", lambda d: d.assign(tc_signal_max=3.0)),
        ("Heavy Rainstorm (rain_mm: 0 -> 80mm)", lambda d: d.assign(rain_mm=80.0)),
        ("HK Public Holiday (is_hk_holiday: 0 -> 1)", lambda d: d.assign(is_hk_holiday=1)),
        ("HK Holiday Eve (is_hk_holiday_eve: 0 -> 1)", lambda d: d.assign(is_hk_holiday_eve=1)),
        ("HK Long-Weekend Last Day (0 -> 1)", lambda d: d.assign(is_hk_long_weekend_last_day=1)),
        ("CN Golden Week (is_cn_golden_week: 0 -> 1)", lambda d: d.assign(is_cn_golden_week=1)),
        (
            "Sister-Port Surge (+20% Lo Wu & Futian lag_1)",
            lambda d: d.assign(lo_wu_lag1=d["lo_wu_lag1"] * 1.2, futian_lag1=d["futian_lag1"] * 1.2),
        ),
        ("HKD/CNY FX Shock (cny_hkd_chg30: +3%)", lambda d: d.assign(cny_hkd_chg30=0.03)),
        ("HKD/CNY FX Shock (cny_hkd_chg30: -3%)", lambda d: d.assign(cny_hkd_chg30=-0.03)),
    ]

    results = []
    for name, fn in scenarios:
        shocked = fn(base_df.copy())
        pred = float(np.mean(predict_total(model, shocked, DAILY_FEATURES, log_residual=True)))
        delta = pred - base_pred
        pct = (delta / base_pred * 100.0) if base_pred > 0 else 0.0
        results.append(
            {
                "scenario": name,
                "baseline_pax": round(base_pred, 0),
                "shocked_pax": round(pred, 0),
                "delta_pax": round(delta, 0),
                "delta_pct": round(pct, 2),
            }
        )
    return results


def _write_md(report: dict) -> None:
    lines = [
        "# Model Explainability & Stress Testing (`direct_lgbm_3d`, h=1)",
        "",
        "All diagnostics are computed **out-of-sample** on the last 28-day holdout (`>= 2026-11-11`) using LightGBM trained strictly before the cut (`< 2026-11-11`).",
        "",
    ]
    for direction, blk in report["directions"].items():
        lines += [
            f"## {direction}",
            "",
            f"Global SHAP beeswarm plot: `{blk['shap_summary_plot']}`",
            "",
            "### Top 12 Features — Holdout Permutation Importance (ΔWMAPE) vs. LightGBM Gain & Global SHAP",
            "",
            "| Feature | Holdout ΔWMAPE (pp) | Std (pp) | LGB Gain % | Mean |SHAP| (log-res) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        shap_map = {r["feature"]: r["mean_abs_shap"] for r in blk["global_shap"]}
        for row in blk["permutation_importance"][:12]:
            sh = shap_map.get(row["feature"], "")
            lines.append(
                f"| `{row['feature']}` | {row['delta_wmape_pp']:+.4f} | {row['delta_wmape_std']:.4f} | "
                f"{row['lgb_gain_pct']:.2f}% | {sh} |"
            )

        neg = [r for r in blk["permutation_importance"] if r["delta_wmape_pp"] < -0.02]
        if neg:
            lines += [
                "",
                f"> **Pruning candidates (negative ΔWMAPE on holdout):** "
                + ", ".join(f"`{r['feature']}` ({r['delta_wmape_pp']:+.3f} pp)" for r in neg[:5]),
            ]

        lines += [
            "",
            "### Domain Sensitivity Analysis (Huanggang Weekday What-If Stress Tests)",
            "",
            "| Scenario | Baseline (pax) | Shocked (pax) | Δ Passengers | Δ % |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for s in blk["sensitivity"]:
            lines.append(
                f"| {s['scenario']} | {int(s['baseline_pax']):,} | {int(s['shocked_pax']):,} | "
                f"{int(s['delta_pax']):+,} | {s['delta_pct']:+.2f}% |"
            )
        lines.append("")

    (ROOT / "EXPLAINABILITY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    panel = pd.read_csv(ART / "daily_panel.csv", parse_dates=["date"])
    report = {"cut": "", "directions": {}}
    for direction in ("Arrival", "Departure"):
        part = _ready(panel[panel["direction"] == direction])
        dates = list(pd.Series(part["date"].unique()).sort_values())
        cut = pd.Timestamp(dates[-28])
        report["cut"] = str(cut.date())
        train = part[part["date"] < cut]
        test = part[part["date"] >= cut].copy()

        model = _fit_lgb(train, DAILY_FEATURES, "total", log_residual=True)
        top_shap, plot_path = _global_shap(model, test, direction)
        perm = _permutation_importance(model, test, n_repeats=10)
        sens = _sensitivity_analysis(model, test)
        report["directions"][direction] = {
            "shap_summary_plot": plot_path,
            "global_shap": top_shap,
            "permutation_importance": perm,
            "sensitivity": sens,
        }
        print(f"=== {direction} Top 5 Holdout Permutation Features ===")
        for r in perm[:5]:
            print(f"  {r['feature']:28s} dWMAPE={r['delta_wmape_pp']:+.4f}pp  gain={r['lgb_gain_pct']:.2f}%")
        print(f"=== {direction} Key Stress Tests ===")
        for s in sens[:6]:
            print(f"  {s['scenario']:46s} {s['delta_pct']:+.2f}% ({int(s['delta_pax']):+,} pax)")

    ART.mkdir(parents=True, exist_ok=True)
    (ART / "explainability.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_md(report)
    print("wrote EXPLAINABILITY.md and artifacts/explainability.json")


if __name__ == "__main__":
    main()
