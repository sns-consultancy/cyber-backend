# calibrate_threshold.py
import os, json, numpy as np, joblib

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
OUT_PATH = os.getenv("THRESHOLD_PATH", "threshold.json")
ALPHA = float(os.getenv("ALPHA", "0.02"))  # target false-positive rate

rng = np.random.default_rng(123)

def sample_normals(n=5000):
    # Match your training means/stds
    Xn = np.column_stack([
        rng.normal(1000, 200, n),   # packets_per_second
        rng.normal(5e5, 1e5, n),    # bytes_per_second
        rng.normal(1, 1, n),        # failed_login_attempts
        rng.normal(8, 3, n),        # outbound_connections
    ]).astype(float)
    Xn = np.clip(Xn, 0.0, None)
    return Xn

if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    X = sample_normals()
    # decision_function: >0 normal, <0 anomaly
    dec = model.decision_function(X)
    tau = float(np.quantile(dec, ALPHA))  # e.g., 2nd percentile of normals
    out = {"decision_threshold": tau, "alpha": ALPHA, "n": len(X)}
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT_PATH}: {out}")
