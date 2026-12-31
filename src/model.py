import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

FEATURES = ["cpu_pct", "mem_pct", "latency_ms", "error_rate"]


def rolling_zscore_baseline(df: pd.DataFrame, window: int = 60, threshold: float = 3.5) -> np.ndarray:
    """Simple statistical baseline: flags a row if ANY metric exceeds `threshold` std devs from its 60-min mean."""
    preds = np.zeros(len(df), dtype=int)
    for col in FEATURES:
        rolling_mean = df[col].rolling(window=window, min_periods=10).mean()
        rolling_std = df[col].rolling(window=window, min_periods=10).std().replace(0, np.nan)
        z = (df[col] - rolling_mean).abs() / rolling_std
        preds = np.where(z > threshold, 1, preds)
    return preds


def evaluate_model(name: str, y_true: np.ndarray, y_pred: np.ndarray, df: pd.DataFrame) -> None:
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    print(f"\n=== {name} ===")
    print(f"Precision: {p:.3f} | Recall: {r:.3f} | F1 Score: {f1:.3f}")
    print(f"Flagged: {y_pred.sum()} / {len(y_pred)} rows")

    # Show recall per failure type so you see WHAT each model catches or misses
    temp = df[["anomaly_type"]].copy()
    temp["true"] = y_true
    temp["pred"] = y_pred
    print("Detection rate by failure type:")
    for atype in ["latency_spike", "memory_leak", "silent_error_surge", "resource_saturation"]:
        sub = temp[temp["anomaly_type"] == atype]
        caught = sub["pred"].sum()
        print(f"  - {atype:20s}: {caught:3d} / {len(sub):3d} caught ({caught / len(sub) * 100:.1f}%)")


if __name__ == "__main__":
    df = pd.read_csv("data/server_metrics.csv")
    X = df[FEATURES]
    y_true = df["is_anomaly"].values

    # 1. Baseline: Rolling Z-Score
    z_preds = rolling_zscore_baseline(df, window=60, threshold=3.5)
    evaluate_model("Rolling Z-Score Baseline (threshold=3.5)", y_true, z_preds, df)

    # 2. ML Model: Isolation Forest (unsupervised - NO labels passed to fit!)
    iso = IsolationForest(
        n_estimators=100,
        max_samples="auto",
        contamination=0.035,  # approx expected anomaly rate (~3.5%)
        random_state=42,
    )
    iso.fit(X)

    # IsolationForest returns -1 for anomaly, 1 for normal -> convert to 1 / 0
    raw_preds = iso.predict(X)
    iso_preds = np.where(raw_preds == -1, 1, 0)
    evaluate_model("Isolation Forest (contamination=0.035)", y_true, iso_preds, df)

    # Save predictions + anomaly scores for SHAP & dashboard later
    df["zscore_pred"] = z_preds
    df["iso_pred"] = iso_preds
    # Lower decision_function = more anomalous; flip sign so higher score = more anomalous
    df["anomaly_score"] = (-iso.decision_function(X)).round(4)
    df.to_csv("data/scored_metrics.csv", index=False)
    print("\nSaved predictions to data/scored_metrics.csv")