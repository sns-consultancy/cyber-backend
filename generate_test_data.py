import csv
import numpy as np

rng = np.random.default_rng(42)

def make_data(n_normal=1000, n_anom=80):
    # Normal-ish around your training means
    Xn = np.column_stack([
        rng.normal(1000, 200, n_normal),   # packets_per_second
        rng.normal(5e5, 1e5, n_normal),    # bytes_per_second
        rng.normal(1, 1, n_normal),        # failed_login_attempts
        rng.normal(8, 3, n_normal),        # outbound_connections
    ]).astype(float)

    # Anomaly modes (spikes + low-traffic)
    Xa1 = np.column_stack([
        rng.uniform(2500, 5000, n_anom//3),
        rng.uniform(1.5e6, 3e6, n_anom//3),
        rng.uniform(10, 25,  n_anom//3),
        rng.uniform(30, 80,  n_anom//3),
    ])
    Xa2 = np.column_stack([
        rng.uniform(50, 300,  n_anom//3),
        rng.uniform(5e4, 2e5, n_anom//3),
        rng.uniform(0, 1,     n_anom//3),
        rng.uniform(0, 2,     n_anom//3),
    ])
    rest = n_anom - 2*(n_anom//3)
    Xa3 = np.column_stack([
        rng.uniform(2200, 4500, rest),
        rng.uniform(1.2e6, 2.2e6, rest),
        rng.uniform(6, 20, rest),
        rng.uniform(18, 50, rest),
    ])
    Xa = np.vstack([Xa1, Xa2, Xa3]).astype(float)

    X = np.vstack([Xn, Xa])

    # ---- SANITIZE: clip everything to >= 0 to satisfy API schema ----
    X = np.clip(X, 0.0, None)

    y = np.array([0]*len(Xn) + [1]*len(Xa))  # 0=normal, 1=anomaly
    idx = rng.permutation(len(X))
    return X[idx], y[idx]

if __name__ == "__main__":
    X, y = make_data()
    with open("test_data.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["packets_per_second","bytes_per_second","failed_login_attempts","outbound_connections","label"])
        for row, label in zip(X, y):
            w.writerow([*row, int(label)])
    print("Wrote test_data.csv")
