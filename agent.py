#!/usr/bin/env python3
"""
Unified Cyber Client

Modes:
  1) rest-sensor  : Collect real local host metrics (psutil) and POST to /predict
  2) ws-sim       : Generate synthetic normal/anomalous samples and stream via WebSocket
  3) rest-sim     : Generate synthetic samples and POST to /predict (no psutil needed)

Examples:
  # Real metrics -> REST every 1s
  python agent.py --mode rest-sensor --api http://127.0.0.1:8000/predict --sample-secs 1.0

  # Synthetic -> WebSocket at 2 msgs/sec with 20% anomalies
  python agent.py --mode ws-sim --ws ws://127.0.0.1:8010/ws --rate-hz 2 --anom-prob 0.2

  # Synthetic -> REST at ~5 msgs/sec, burst of 2 each tick
  python agent.py --mode rest-sim --api http://127.0.0.1:8000/predict --rate-hz 5 --burst 2
"""

import argparse
import asyncio
import json
import random
import time
from typing import Optional

import numpy as np

# Optional imports by mode
try:
    import psutil  # only used in rest-sensor
except Exception:
    psutil = None

try:
    import requests  # REST client
except Exception:
    requests = None

try:
    import websockets  # WS client
except Exception:
    websockets = None


# -----------------------------
# Synthetic sampler
# -----------------------------
def sample(normal: bool = True, rng: Optional[np.random.Generator] = None) -> dict:
    rng = rng or np.random.default_rng()
    if normal:
        pps = rng.normal(1500, 300)
        bps = rng.normal(1.5e6, 3e5)
        fails = max(0.0, rng.normal(3, 2))
        outs = max(0.0, rng.normal(40, 10))
    else:
        pps = rng.normal(6000, 800)
        bps = rng.normal(8e6, 1e6)
        fails = max(0.0, rng.normal(25, 5))
        outs = max(0.0, rng.normal(140, 20))

    return {
        "packets_per_second": float(max(0.0, pps)),
        "bytes_per_second": float(max(0.0, bps)),
        "failed_login_attempts": float(fails),
        "outbound_connections": float(outs),
    }


# -----------------------------
# Local metrics helpers (psutil)
# -----------------------------
def nonlocal_established(conns) -> int:
    """Count non-local established TCP connections."""
    c = 0
    for cx in conns:
        try:
            if cx.laddr and cx.raddr and cx.status == psutil.CONN_ESTABLISHED:
                if cx.raddr.ip not in ("127.0.0.1", "::1"):
                    c += 1
        except Exception:
            pass
    return c


def loop_rest_sensor(api: str, sample_secs: float, avg_pkt_bytes: float):
    if psutil is None:
        raise RuntimeError("psutil is required for --mode rest-sensor. pip install psutil")
    if requests is None:
        raise RuntimeError("requests is required for REST modes. pip install requests")

    prev = psutil.net_io_counters()
    print(f"[rest-sensor] posting to {api} every {sample_secs}s (Ctrl+C to stop)")

    while True:
        try:
            time.sleep(sample_secs)
            cur = psutil.net_io_counters()

            bytes_now = (cur.bytes_sent + cur.bytes_recv) - (prev.bytes_sent + prev.bytes_recv)
            bps = max(0.0, bytes_now / sample_secs)

            pkts_now = (
                getattr(cur, "packets_sent", 0) + getattr(cur, "packets_recv", 0)
                - getattr(prev, "packets_sent", 0) - getattr(prev, "packets_recv", 0)
            )
            pps = (pkts_now / sample_secs) if pkts_now > 0 else (bps / avg_pkt_bytes)

            try:
                outbound = nonlocal_established(psutil.net_connections(kind="tcp"))
            except Exception:
                outbound = 0

            payload = {
                "packets_per_second": float(pps),
                "bytes_per_second": float(bps),
                "failed_login_attempts": 0.0,
                "outbound_connections": float(outbound),
            }

            try:
                r = requests.post(api, json=payload, timeout=5)
                r.raise_for_status()
                data = r.json()
                print(
                    f"pps={payload['packets_per_second']:.1f}  "
                    f"bps={payload['bytes_per_second']:.0f}  "
                    f"out={outbound}  is_anom={data.get('is_anomaly')}  "
                    f"score={float(data.get('score', 0.0)):.4f}"
                )
            except Exception as e:
                print("Request failed:", e, getattr(r, "text", ""))

            prev = cur
        except KeyboardInterrupt:
            print("\n[rest-sensor] stopped.")
            break


async def loop_ws_sim(
    ws_url: str,
    rate_hz: float,
    anom_prob: float,
    burst: int,
):
    if websockets is None:
        raise RuntimeError("websockets is required for --mode ws-sim. pip install websockets")

    dt = 1.0 / max(0.1, rate_hz)
    print(f"[ws-sim] connecting to {ws_url}  (rate={rate_hz} Hz, anom_prob={anom_prob}, burst={burst})")
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({"type": "ping"}))
        try:
            hello = await asyncio.wait_for(ws.recv(), timeout=2.0)
        except asyncio.TimeoutError:
            hello = "(no greeting)"
        print("connected:", hello)

        while True:
            try:
                for _ in range(max(1, burst)):
                    payload = sample(normal=(random.random() > anom_prob))
                    await ws.send(json.dumps(payload))

                # opportunistically drain small server messages
                t0 = time.time()
                while True:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=0.01)
                        print("<-", msg)
                    except asyncio.TimeoutError:
                        break
                    if time.time() - t0 > 0.05:
                        break

                await asyncio.sleep(dt)
            except KeyboardInterrupt:
                print("\n[ws-sim] stopped.")
                break


def loop_rest_sim(
    api: str,
    rate_hz: float,
    anom_prob: float,
    burst: int,
):
    if requests is None:
        raise RuntimeError("requests is required for REST modes. pip install requests")

    dt = 1.0 / max(0.1, rate_hz)
    print(f"[rest-sim] posting to {api}  (rate={rate_hz} Hz, anom_prob={anom_prob}, burst={burst})")
    try:
        while True:
            t_start = time.time()
            for _ in range(max(1, burst)):
                payload = sample(normal=(random.random() > anom_prob))
                try:
                    r = requests.post(api, json=payload, timeout=5)
                    r.raise_for_status()
                    data = r.json()
                    print(
                        f"SENT anom~{1-int(payload['packets_per_second']<5000)} | "
                        f"is_anom={data.get('is_anomaly')}  "
                        f"decision={float(data.get('decision', 0.0)):.4f}  "
                        f"score={float(data.get('score', 0.0)):.4f}"
                    )
                except Exception as e:
                    print("Request failed:", e, getattr(r, "text", ""))
            # pacing
            dt_sleep = dt - (time.time() - t_start)
            if dt_sleep > 0:
                time.sleep(dt_sleep)
    except KeyboardInterrupt:
        print("\n[rest-sim] stopped.")


def main():
    ap = argparse.ArgumentParser(description="Unified Cyber Client (REST sensor | WS sim | REST sim)")
    ap.add_argument("--mode", choices=["rest-sensor", "ws-sim", "rest-sim"], required=True)

    # REST settings
    ap.add_argument("--api", default="http://127.0.0.1:8000/predict", help="FastAPI /predict endpoint")

    # Sensor loop settings
    ap.add_argument("--sample-secs", type=float, default=1.0, help="Sampling interval for rest-sensor (seconds)")
    ap.add_argument("--avg-pkt-bytes", type=float, default=600.0, help="Fallback avg packet size if counters missing")

    # WS / sim settings
    ap.add_argument("--ws", default="ws://127.0.0.1:8010/ws", help="WebSocket server URL for ws-sim")
    ap.add_argument("--rate-hz", type=float, default=2.0, help="messages per second (ws-sim/rest-sim)")
    ap.add_argument("--anom-prob", type=float, default=0.1, help="probability of anomaly per message")
    ap.add_argument("--burst", type=int, default=1, help="send this many messages per tick")

    args = ap.parse_args()

    if args.mode == "rest-sensor":
        loop_rest_sensor(args.api, args.sample_secs, args.avg_pkt_bytes)
    elif args.mode == "rest-sim":
        loop_rest_sim(args.api, args.rate_hz, args.anom_prob, args.burst)
    else:  # ws-sim
        asyncio.run(loop_ws_sim(args.ws, args.rate_hz, args.anom_prob, args.burst))


if __name__ == "__main__":
    main()
