# predict_csv.py
"""
Reads a CSV of rows and POSTs each to /predict, printing results.
"""
import argparse, csv, json, time
import requests

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/predict")
    ap.add_argument("--csv", default="test_rows.csv")
    args = ap.parse_args()

    with open(args.csv, newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=1):
            payload = {
                "packets_per_second": float(row["packets_per_second"]),
                "bytes_per_second": float(row["bytes_per_second"]),
                "failed_login_attempts": float(row["failed_login_attempts"]),
                "outbound_connections": float(row["outbound_connections"]),
            }
            r = requests.post(args.url, json=payload, timeout=10)
            print(f"Row {i}: status={r.status_code} body={r.text}")
            time.sleep(0.05)

if __name__ == "__main__":
    main()
