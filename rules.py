# rules.py
from __future__ import annotations
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass
import math
import re
from time import time

# Simple in-memory baselines (swap for DB table later)
_BASELINES = {}  # key=(tenant, entity, feature) -> {"avg":..., "std":..., "n":..., "ts":...}

@dataclass
class Hit:
    id: str
    title: str
    severity: str
    reason: str

def _zscore(val: float, avg: float, std: float, min_std: float = 1.0) -> float:
    return 0.0 if std < min_std else (val - avg) / std

def _upd_baseline(tenant: str, entity: str, feature: str, value: float):
    key = (tenant, entity, feature)
    rec = _BASELINES.get(key)
    if not rec:
        _BASELINES[key] = {"avg": value, "std": 0.0, "n": 1, "ts": time()}
        return
    n = rec["n"]
    # Welford update
    delta = value - rec["avg"]
    rec["avg"] += delta / (n + 1)
    rec["std"] = math.sqrt(((n - 1) * (rec["std"] ** 2) + delta * (value - rec["avg"])) / max(1, n))
    rec["n"] = n + 1
    rec["ts"] = time()

def rule_score(payload: Dict[str, Any]) -> Tuple[float, List[Hit]]:
    """
    Lightweight heuristic layer applied on /predict* inputs.
    Returns: (rule_score in 0..1, hits)
    """
    hits: List[Hit] = []
    pps = float(payload.get("packets_per_second", 0))
    bps = float(payload.get("bytes_per_second", 0))
    fails = float(payload.get("failed_login_attempts", 0))
    outs = float(payload.get("outbound_connections", 0))
    entity = str(payload.get("entity") or "local")

    # Baseline z-scores (entity-level)
    for feat, val in [("pps", pps), ("bps", bps), ("fails", fails), ("outs", outs)]:
        _upd_baseline("default", entity, feat, val)
    bz = {}
    for feat, val in [("pps", pps), ("bps", bps), ("fails", fails), ("outs", outs)]:
        rec = _BASELINES.get(("default", entity, feat), {"avg": 0.0, "std": 1.0})
        bz[feat] = abs(_zscore(val, rec["avg"], rec["std"]))

    # Heuristics
    if fails >= 5 and outs >= 20:
        hits.append(Hit("r_privilege_abuse", "Suspicious auth + spikes", "P2",
                        f"{fails} failed logins with {outs} outbound conns"))

    if bps >= 50_000_000 and outs >= 100:  # ~50 Mbps + fan-out
        hits.append(Hit("r_exfil_fanout", "Possible data exfiltration", "P1",
                        f"{bps} B/s to {outs} destinations"))

    if bz["pps"] > 4 or bz["bps"] > 4:
        hits.append(Hit("r_traffic_outlier", "Traffic outlier vs baseline", "P2",
                        f"z(pps)={bz['pps']:.1f} z(bps)={bz['bps']:.1f}"))

    score = min(1.0, 0.2 * len(hits) + 0.1 * (bz["pps"] + bz["bps"]) / 10.0)
    return score, hits

# ---------- /ingest detectors ----------

def _det_ransomware(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    # Example: rapid file ops, encrypted extensions, SMB floods
    if event.get("source") == "endpoint" and event.get("encrypted_files", 0) > 50:
        return {"detector": "det_ransomware", "risk": 0.9, "severity": "P1",
                "title": "Ransomware behavior", "message": "Mass encryption on host",
                "entity": event.get("host", "endpoint")}
    return None

def _det_exfiltration(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if event.get("source") == "network" and event.get("outbound_bps", 0) > 50_000_000 and event.get("unique_dests_5m", 0) > 100:
        return {"detector": "det_exfiltration", "risk": 0.85, "severity": "P1",
                "title": "Possible data exfiltration", "message": "High egress + destination fan-out",
                "entity": event.get("host", "net")}
    return None

def _det_bec(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if event.get("source") == "email":
        subj = (event.get("email_subject") or "").lower()
        redflags = ["urgent", "wire", "invoice", "update", "bank", "payment"]
        if any(w in subj for w in redflags) and event.get("display_name_domain_mismatch"):
            return {"detector": "det_bec", "risk": 0.8, "severity": "P2",
                    "title": "BEC heuristic", "message": f"Suspicious subject: {subj}",
                    "entity": event.get("recipient", "mail")}
    return None

def _det_api_misconfig(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if event.get("source") == "cloud" and (event.get("bucket_public") or event.get("api_cors") == "*"
                                           or event.get("admin_without_mfa")):
        return {"detector": "det_api_misconfig", "risk": 0.75, "severity": "P2",
                "title": "Cloud/API misconfiguration",
                "message": "Public bucket or overly permissive CORS or admin without MFA",
                "entity": event.get("resource", "cloud")}
    return None

def _det_impossible_travel(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if event.get("source") == "auth" and event.get("geo_distance_km", 0) > 5000 and event.get("minutes_since_last_login", 0) < 60:
        return {"detector": "det_impossible_travel", "risk": 0.7, "severity": "P2",
                "title": "Impossible travel", "message": "Far geo logins in short interval",
                "entity": event.get("user", "user")}
    return None

def _det_privilege_misuse(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if event.get("source") == "auth" and (event.get("sudden_role_change") or event.get("disabled_mfa") or event.get("mass_downloads")):
        return {"detector": "det_privilege_misuse", "risk": 0.7, "severity": "P2",
                "title": "Privilege misuse / UEBA", "message": "Admin change/MFA off/mass downloads",
                "entity": event.get("user", "user")}
    return None

_DETECTORS = [
    _det_ransomware, _det_exfiltration, _det_bec,
    _det_api_misconfig, _det_impossible_travel, _det_privilege_misuse
]

def run_detectors(tenant: str, event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for det in _DETECTORS:
        out = det(event)
        if out:
            out["tenant"] = tenant
            return out
    return None
