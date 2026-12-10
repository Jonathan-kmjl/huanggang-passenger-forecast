"""15-minute congestion classifier.

Trains only after collect_queue.py has stored snapshots. Very Busy is rare,
so the booster uses class_weight='balanced'. The score is macro F1, plus a
precision-recall curve for Very Busy (class 2). Accuracy is not the score.
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from src.etl import ROOT, load_calendars
from src.features import queue_feature_row
from src.ports import QUEUE_FEATURES, QUEUE_TO_PORT, TRAIN_STATUS

ART = ROOT / "artifacts"
CSV_PATH = ROOT / "data" / "raw" / "queue_snapshots.csv"
MIN_ROWS = 200


def load_snapshots() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise SystemExit(f"No snapshots at {CSV_PATH}. Run python -m src.collect_queue on a schedule first.")
    df = pd.read_csv(CSV_PATH)
    df["fetched_at"] = pd.to_datetime(df["fetched_at"])
    df["port_id"] = df["port_code"].map(QUEUE_TO_PORT)
    df = df.dropna(subset=["port_id"])
    df = df.sort_values(["port_id", "traveler_group", "direction", "fetched_at"])
    df["status_lag1"] = df.groupby(["port_id", "traveler_group", "direction"])["status"].shift(1)
    return df


def build_matrix(df: pd.DataFrame) -> pd.DataFrame:
    hk, cn, _golden = load_calendars()
    rows = []
    for rec in df.itertuples(index=False):
        row = queue_feature_row(
            rec.fetched_at.to_pydatetime().replace(tzinfo=None),
            rec.port_id,
            rec.traveler_group,
            rec.direction,
            rec.status_lag1,
            hk,
            cn,
        )
        row["status"] = int(rec.status)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    import lightgbm as lgb
    from sklearn.metrics import classification_report, f1_score, precision_recall_curve
    from sklearn.model_selection import TimeSeriesSplit

    raw = load_snapshots()
    usable = raw[raw["status"].isin(TRAIN_STATUS)].sort_values("fetched_at")
    if len(usable) < MIN_ROWS:
        raise SystemExit(
            f"{len(usable)} labelled rows. Need {MIN_ROWS} before a score means anything. Keep the cron running."
        )
    frame = build_matrix(usable).reset_index(drop=True)
    frame["fetched_at"] = usable["fetched_at"].to_numpy()
    X = frame[QUEUE_FEATURES].copy()
    for col in ("port_id", "traveler_group", "direction"):
        X[col] = X[col].astype("category")
    y = frame["status"].to_numpy()
    # Split by unique snapshot timestamps so simultaneous multi-port rows never
    # straddle a train/test boundary.
    unique_ts = pd.Series(frame["fetched_at"].unique()).sort_values().to_numpy()
    splits = TimeSeriesSplit(n_splits=min(4, max(2, len(unique_ts) - 1)))
    f1s = []
    last_test = None
    for train_ts_idx, test_ts_idx in splits.split(unique_ts):
        train_ts = set(unique_ts[train_ts_idx])
        test_ts = set(unique_ts[test_ts_idx])
        train_mask = frame["fetched_at"].isin(train_ts).to_numpy()
        test_mask = frame["fetched_at"].isin(test_ts).to_numpy()
        model = lgb.LGBMClassifier(
            objective="multiclass",
            class_weight="balanced",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=7,
            verbosity=-1,
            n_jobs=-1,
        )
        model.fit(X.loc[train_mask], y[train_mask])
        pred = model.predict(X.loc[test_mask])
        f1s.append(f1_score(y[test_mask], pred, average="macro", labels=list(TRAIN_STATUS), zero_division=0))
        last_test = (y[test_mask], pred, model.predict_proba(X.loc[test_mask]), model.classes_)
    y_true, y_pred, proba, classes = last_test
    print(classification_report(y_true, y_pred, labels=list(TRAIN_STATUS), zero_division=0))
    ART.mkdir(parents=True, exist_ok=True)
    report = {"macro_f1_folds": [round(float(v), 3) for v in f1s], "macro_f1_mean": round(float(sum(f1s) / len(f1s)), 3)}
    if 2 in set(y_true) and 2 in set(classes):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        col = list(classes).index(2)
        precision, recall, _ = precision_recall_curve(y_true == 2, proba[:, col])
        plt.figure()
        plt.plot(recall, precision)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Very Busy")
        plt.tight_layout()
        plt.savefig(ART / "pr_very_busy.png")
        plt.close()
        report["pr_curve"] = str(ART / "pr_very_busy.png")
    else:
        report["pr_curve"] = "class 2 (Very Busy) was absent in the last test fold"
    final = lgb.LGBMClassifier(
        objective="multiclass",
        class_weight="balanced",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=7,
        verbosity=-1,
        n_jobs=-1,
    )
    final.fit(X, y)
    joblib.dump({"model": final, "features": QUEUE_FEATURES}, ART / "queue_model.joblib")
    (ART / "queue_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
