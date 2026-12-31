import numpy as np
import pandas as pd


def generate_server_metrics(minutes: int = 24 * 60 * 7, seed: int = 42) -> pd.DataFrame:
    """
    Simulates realistic minute-by-minute server metrics over 7 days (10,080 rows)
    and injects 4 distinct real-world failure patterns with ground-truth labels.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(minutes)
    timestamps = pd.date_range(start="2026-12-20 00:00:00", periods=minutes, freq="min")

    # 1. Daily traffic cycle (quiet at night, busy in afternoon)
    daily_cycle = 0.5 + 0.5 * np.sin(2 * np.pi * (t - 360) / (24 * 60))

    # 2. Normal baseline metrics
    cpu_pct = 25 + 35 * daily_cycle + rng.normal(0, 3.0, minutes)
    mem_pct = 48 + 10 * daily_cycle + rng.normal(0, 1.5, minutes)
    latency_ms = 40 + 35 * daily_cycle + rng.normal(0, 4.0, minutes)
    error_rate = np.clip(0.15 + 0.1 * daily_cycle + rng.normal(0, 0.05, minutes), 0.01, None)

    # Labels: 0 = normal, 1 = anomaly (ONLY for testing/scoring later, never for training!)
    is_anomaly = np.zeros(minutes, dtype=int)
    anomaly_type = np.full(minutes, "normal", dtype=object)

    # 3. Inject 4 failure scenarios
    # A: Sudden Latency Spike
    for start in [1200, 4100, 7200]:
        end = start + 25
        latency_ms[start:end] += rng.uniform(120, 220, end - start)
        is_anomaly[start:end] = 1
        anomaly_type[start:end] = "latency_spike"

    # B: Gradual Memory Leak
    leak_start, leak_end = 2600, 2850
    mem_pct[leak_start:leak_end] += np.linspace(0, 42, leak_end - leak_start)
    is_anomaly[leak_start + 80 : leak_end] = 1
    anomaly_type[leak_start + 80 : leak_end] = "memory_leak"

    # C: Silent Error Surge (CPU looks fine, errors jump)
    err_start, err_end = 5600, 5660
    error_rate[err_start:err_end] += rng.uniform(3.5, 6.5, err_end - err_start)
    is_anomaly[err_start:err_end] = 1
    anomaly_type[err_start:err_end] = "silent_error_surge"

    # D: Full Resource Saturation (CPU + latency + errors all spike)
    sat_start, sat_end = 8800, 8840
    cpu_pct[sat_start:sat_end] += rng.uniform(35, 50, sat_end - sat_start)
    latency_ms[sat_start:sat_end] += rng.uniform(180, 300, sat_end - sat_start)
    error_rate[sat_start:sat_end] += rng.uniform(4.0, 9.0, sat_end - sat_start)
    is_anomaly[sat_start:sat_end] = 1
    anomaly_type[sat_start:sat_end] = "resource_saturation"

    # Save to DataFrame with realistic bounds
    df = pd.DataFrame({
        "timestamp": timestamps,
        "cpu_pct": np.clip(cpu_pct, 1, 100).round(2),
        "mem_pct": np.clip(mem_pct, 5, 100).round(2),
        "latency_ms": np.clip(latency_ms, 5, 1000).round(2),
        "error_rate": np.clip(error_rate, 0.0, 100.0).round(3),
        "is_anomaly": is_anomaly,
        "anomaly_type": anomaly_type,
    })
    return df


if __name__ == "__main__":
    df = generate_server_metrics()
    out_path = "data/server_metrics.csv"
    df.to_csv(out_path, index=False)

    print(f"Saved {len(df)} rows to {out_path}")
    print("\nBreakdown:")
    print(df["anomaly_type"].value_counts())
    print(f"\nActual anomaly ratio (true contamination): {df['is_anomaly'].mean():.4f}")