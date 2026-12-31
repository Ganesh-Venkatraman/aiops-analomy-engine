import pandas as pd
import numpy as np
import shap
from sklearn.ensemble import IsolationForest

FEATURES = ["cpu_pct", "mem_pct", "latency_ms", "error_rate"]


def explain_anomalies():
    df = pd.read_csv("data/scored_metrics.csv")
    X = df[FEATURES]

    # Train the same Isolation Forest
    iso = IsolationForest(
        n_estimators=100,
        max_samples="auto",
        contamination=0.035,
        random_state=42,
    )
    iso.fit(X)

    # Use TreeExplainer (fast, exact SHAP for tree-based models like Isolation Forest)
    explainer = shap.TreeExplainer(iso)

    print("=== SHAP Root-Cause Explanations (1 Sample per Failure Type) ===")
    for atype in ["latency_spike", "memory_leak", "silent_error_surge", "resource_saturation"]:
        # Grab the first row of this failure type that the model actually caught
        sample_df = df[(df["anomaly_type"] == atype) & (df["iso_pred"] == 1)]
        if sample_df.empty:
            continue

        row = sample_df.iloc[0]
        row_X = X.loc[[row.name]]

        # Compute SHAP values for this single row
        # In IsolationForest, NEGATIVE SHAP value = pushed the point toward being an anomaly
        shap_vals = explainer.shap_values(row_X)[0]

        # Flip sign so POSITIVE % = bigger culprit causing the anomaly
        impact = np.maximum(-shap_vals, 0)
        total = impact.sum()
        pct = (impact / total * 100) if total > 0 else np.zeros_like(impact)

        # Sort from biggest culprit to smallest
        ranked = sorted(
            zip(FEATURES, row_X.iloc[0].values, pct),
            key=lambda x: x[2],
            reverse=True,
        )

        print(f"\n[{atype.upper()}] at {row['timestamp']} (score: {row['anomaly_score']})")
        for feat, val, contribution in ranked:
            bar = "█" * int(contribution // 5)
            print(f"  - {feat:11s} = {val:6.2f} | contribution: {contribution:5.1f}%  {bar}")


if __name__ == "__main__":
    explain_anomalies()