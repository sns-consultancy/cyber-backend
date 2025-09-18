import csv, statistics, requests

API = "http://127.0.0.1:8000/predict"

tp=fp=tn=fn=0
scores=[]
bad_rows=0

def nz(x):  # non-negative
    x = float(x)
    return 0.0 if x < 0 else x

with open("test_data.csv", newline="") as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader, start=1):
        payload = {
            "packets_per_second":   nz(row["packets_per_second"]),
            "bytes_per_second":     nz(row["bytes_per_second"]),
            "failed_login_attempts":nz(row["failed_login_attempts"]),
            "outbound_connections": nz(row["outbound_connections"]),
        }
        try:
            r = requests.post(API, json=payload, timeout=10)
            r.raise_for_status()
            pred = r.json()
        except requests.HTTPError as e:
            bad_rows += 1
            # show why it failed and continue
            print(f"[ROW {i}] {e}  payload={payload}  body={r.text}")
            continue

        y_true = int(row["label"])
        y_pred = 1 if pred["is_anomaly"] else 0
        scores.append(pred["score"])

        if y_true==1 and y_pred==1: tp+=1
        elif y_true==0 and y_pred==0: tn+=1
        elif y_true==0 and y_pred==1: fp+=1
        else: fn+=1

N = tp+tn+fp+fn
acc = (tp+tn)/N if N else 0.0
print(f"Samples={N}  Acc={acc:.3f}  TP={tp} FP={fp} TN={tn} FN={fn}  (skipped={bad_rows})")
if scores:
    print(f"Score(mean)={statistics.mean(scores):.4f}  Score(stdev)={statistics.pstdev(scores):.4f}")
