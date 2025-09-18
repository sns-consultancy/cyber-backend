#!/usr/bin/env python3
"""
train_model.py — trains an IsolationForest anomaly detector and saves model.joblib

This script generates a synthetic dataset representing normal network behavior and
malicious/anomalous traffic. It then trains an IsolationForest model wrapped in a
scikit-learn Pipeline with StandardScaler, and saves the fitted pipeline to disk
as `model.joblib` for use by the FastAPI backend.

Feature order (very important — must match the API payload):
    1) packets_per_second
    2) bytes_per_second
    3) failed_logins
    4) outbound_connections

Usage:
    python train_model.py
    # or with options:
    python train_model.py --n_normal 4000 --n_anom 120 --seed 42

The resulting model will be saved to `model.joblib` in the current directory.
"""

from __future__ import annotations
import argparse
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_data(n_normal: int, n_anom: int, rng: np.random.Generator) -> np.ndarray:
    """
    Create synthetic normal and anomalous network-traffic data.

    Returns:
        X (np.ndarray): shape (n_normal + n_anom, 4)
                        columns = [pps, bps, fails, outs]
    """
    # ----- Normal traffic (centered around moderate usage) -----
    # packets/sec, bytes/sec, failed_logins (count), outbound connections
    normal_packets = rng.normal(loc=1500, scale=300, size=n_normal).clip(0)
    normal_bytes   = rng.normal(loc=1.5e6, scale=3e5, size=n_normal).clip(0)
    normal_fails   = rng.normal(loc=3,     scale=2,   size=n_normal).clip(0)
    normal_outs    = rng.normal(loc=40,    scale=10,  size=n_normal).clip(0)

    X_normal = np.column_stack([normal_packets, normal_bytes, normal_fails, normal_outs])

    # ----- Anomalous traffic (significantly higher/abnormal usage) -----
    anom_packets = rng.normal(loc=6000, scale=800,  size=n_anom).clip(0)
    anom_bytes   = rng.normal(loc=8e6,  scale=1e6,  size=n_anom).clip(0)
    anom_fails   = rng.normal(loc=25,   scale=5,    size=n_anom).clip(0)
    anom_outs    = rng.normal(loc=140,  scale=20,   size=n_anom).clip(0)

    X_anom = np.column_stack([anom_packets, anom_bytes, anom_fails, anom_outs])

    return np.vstack([X_normal, X_anom])


def build_pipeline(contamination: float, random_state: int) -> Pipeline:
    """
    Create a Pipeline with StandardScaler and IsolationForest.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )),
    ])


def main():
    parser = argparse.ArgumentParser(description="Train IsolationForest and save model.joblib")
    parser.add_argument("--n_normal", type=int, default=4000, help="Number of normal samples")
    parser.add_argument("--n_anom",   type=int, default=120,  help="Number of anomalous samples")
    parser.add_argument("--seed",     type=int, default=42,   help="RNG seed for reproducibility")

    args = parser.parse_args()

    # Reproducible RNG
    rng = np.random.default_rng(args.seed)

    # Generate dataset
    X = make_data(n_normal=args.n_normal, n_anom=args.n_anom, rng=rng)

    # Contamination approximates the true anomaly rate in the training data
    contamination = float(args.n_anom) / float(args.n_normal + args.n_anom)

    # Build & fit model
    pipe = build_pipeline(contamination=contamination, random_state=args.seed)
    pipe.fit(X)

    # Persist the entire pipeline (scaler + model)
    joblib.dump(pipe, "model.joblib")
    print("Saved model.joblib")
    print(f"Training samples: {X.shape[0]} | Estimated contamination: {contamination:.4f}")


if __name__ == "__main__":
    main()
