# alerts.py
from __future__ import annotations
import os, json, time, hmac, hashlib
from typing import Dict, Any
import requests

# Expect SQLAlchemy models in models.py
try:
    from models import Alert
except Exception:
    Alert = None  # type: ignore

SLACK_WEBHOOK = os.getenv("SLACK_WEBHOOK_URL")  # e.g., https://hooks.slack.com/services/XXX/YYY/ZZZ
EMAIL_TO = os.getenv("ALERT_EMAIL_TO")          # comma list
SMTP_URL = os.getenv("SMTP_URL")                # optional: smtp://user:pass@host:port

# Simple case-id grouping: same detector+entity within 30m goes to same case
_CASE_TTL_SEC = 30 * 60

def _case_id(detector: str, entity: str) -> str:
    seed = f"{detector}|{entity}"
    return hashlib.sha1(seed.encode()).hexdigest()[:16]

def should_insert(db, alert_dict: Dict[str, Any]) -> bool:
    if Alert is None:
        return True
    cid = _case_id(alert_dict["detector"], alert_dict.get("entity", ""))
    cutoff = time.time() - _CASE_TTL_SEC
    row = db.query(Alert).filter(Alert.case_id == cid).order_by(Alert.created_at.desc()).first()
    if not row:
        return True
    return row.created_at.timestamp() < cutoff  # new case after TTL

def insert_alert(db, alert_dict: Dict[str, Any]):
    if Alert is None:
        return None
    rec = Alert(
        tenant=alert_dict.get("tenant","default"),
        detector=alert_dict["detector"],
        severity=alert_dict["severity"],
        risk=alert_dict["risk"],
        title=alert_dict["title"],
        message=alert_dict["message"],
        entity=alert_dict.get("entity",""),
        status="open",
        case_id=_case_id(alert_dict["detector"], alert_dict.get("entity","")),
    )
    db.add(rec); db.commit(); db.refresh(rec)
    return rec

def send_alert(payload: Dict[str, Any]):
    # Slack first
    if SLACK_WEBHOOK:
        try:
            requests.post(SLACK_WEBHOOK, json={
                "text": f"[{payload.get('severity')}] {payload.get('entity')} "
                        f"{payload.get('rule_ids') or ''} (risk {payload.get('risk'):.2f})",
            }, timeout=5)
        except Exception:
            pass
    # Email (very light, relay via SMTP_URL if provided or no-op)
    # You can integrate a proper mailer here; keeping stub to avoid blocking.

def dispatch_notifications(rec):
    send_alert({
        "severity": rec.severity,
        "entity": rec.entity,
        "risk": rec.risk,
        "rule_ids": getattr(rec, "rule_ids", []),
    })
