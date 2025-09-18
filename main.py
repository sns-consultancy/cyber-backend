# main.py
"""
AI-Driven Cybersecurity Threat Detection API (FastAPI)

Endpoints
---------
GET  /                        -> health summary
GET  /health                  -> simple health
GET  /config                  -> current configuration (incl. threshold)
POST /config/reload-threshold -> reload calibrated threshold from file
PUT  /config/threshold        -> set & persist calibrated threshold
GET  /metrics                 -> Prometheus metrics

POST /predict                 -> anomaly prediction (threshold = 0.0)
POST /predict/detailed        -> decision vs calibrated threshold (+risk/rules/alerts)
POST /predict/batch           -> batch detailed decisions
POST /predict/csv             -> CSV in -> CSV out with columns appended

GET  /alerts                  -> list alerts (filters supported)
POST /alerts/{id}/ack         -> acknowledge an alert
POST /alerts/{id}/close       -> close an alert

POST /ingest                  -> normalized event ingest (EXFIL/BEC/etc.)
WS   /ws                      -> live scoring (structured + legacy)
WS   /ws/alerts               -> alert push channel (subscribe by tenant)

Notes
-----
- IsolationForest decision_function(x): >0 => normal, <0 => anomaly
- score_samples(x): higher ≈ more normal (monotonic with normality)
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from io import StringIO
from time import perf_counter
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse, HTMLResponse
from pydantic import BaseModel, Field
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from datetime import datetime
from jinja2 import Template

# =========================
# Config & Logging
# =========================
MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
THRESHOLD_PATH = os.getenv("THRESHOLD_PATH", "threshold.json")
DEFAULT_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.0"))
ALLOWED_ORIGINS = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,*"
).split(",") if o.strip()]
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
DB_URL = os.getenv("DB_URL", "sqlite:///./cyber.db")  # local default

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger("cyber-backend")

def _load_threshold() -> float:
    if not os.path.exists(THRESHOLD_PATH):
        return DEFAULT_THRESHOLD
    try:
        with open(THRESHOLD_PATH) as f:
            return float(json.load(f).get("decision_threshold", DEFAULT_THRESHOLD))
    except Exception as e:
        LOGGER.warning("threshold read failed: %s", e)
        return DEFAULT_THRESHOLD

THRESHOLD = _load_threshold()

# =========================
# DB layer (prefer external db.py/models.py; else local SQLite models)
# =========================
from sqlalchemy import (
    create_engine, Column, Integer, Float, String, DateTime, JSON, func
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session as _SaSession

# Try to use provided db.py
try:
    from db import Base as ExtBase, engine as ExtEngine, get_db as ext_get_db
    from sqlalchemy.orm import Session as ExtSession
    Base: Any = ExtBase
    engine = ExtEngine
    SessionType = ExtSession
    get_db = ext_get_db
    LOGGER.info("Using external DB (db.py)")
except Exception:
    Base = declarative_base()
    engine = create_engine(
        DB_URL,
        connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {},
    )
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    SessionType = _SaSession

    def get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

# Try to use provided models.py; else define local models
try:
    from models import Prediction, Alert
    LOGGER.info("Using external models (models.py)")
except Exception:
    class Prediction(Base):  # minimal but rich enough for UI/metrics
        __tablename__ = "predictions"
        id = Column(Integer, primary_key=True)
        entity = Column(String, nullable=True)
        pps = Column(Float, nullable=False)
        bps = Column(Float, nullable=False)
        fails = Column(Float, nullable=False)
        outs = Column(Float, nullable=False)
        decision = Column(Float, nullable=False)    # IsolationForest decision_function value
        score = Column(Float, nullable=False)       # score_samples value
        threshold = Column(Float, default=0.0)
        is_anomaly = Column(Integer, default=0)     # 0/1
        risk = Column(Float, default=0.0)
        rule_hits = Column(JSON, default=[])
        created_at = Column(DateTime, server_default=func.now(), nullable=False)

    class Alert(Base):
        __tablename__ = "alerts"
        id = Column(Integer, primary_key=True)
        tenant = Column(String, default="default")
        detector = Column(String)
        severity = Column(String)
        risk = Column(Float)
        title = Column(String)
        message = Column(String)
        entity = Column(String)
        status = Column(String, default="open")     # open/ack/closed
        case_id = Column(String)
        rule_ids = Column(JSON, default=[])
        decision = Column(Float, default=0.0)
        threshold = Column(Float, default=0.0)
        payload = Column(JSON, default={})
        created_at = Column(DateTime, server_default=func.now(), nullable=False)

# Ensure tables exist
try:
    Base.metadata.create_all(bind=engine)
except Exception as exc:
    LOGGER.warning("DB init skipped/failed: %s", exc)

# =========================
# Optional helper modules (safe fallbacks)
# =========================
# rules.py
try:
    from rules import rule_score, run_detectors
except Exception:
    def rule_score(_: Dict[str, Any]):
        class _Hit:
            def __init__(self, i: str): self.id = i
        return 0.0, []
    def run_detectors(tenant: str, event: Dict[str, Any]):
        return None

# alerts.py
try:
    from alerts import send_alert, insert_alert, should_insert, dispatch_notifications
except Exception:
    def send_alert(*_, **__): ...
    def insert_alert(db: SessionType, out: Dict[str, Any]):  # create Alert locally
        rec = Alert(
            tenant=out.get("tenant", "default"),
            detector=out.get("detector"),
            severity=out.get("severity","P2"),
            risk=out.get("risk",0.5),
            title=out.get("title","Security alert"),
            message=out.get("message",""),
            entity=out.get("entity",""),
            case_id=f"{out.get('detector','')}|{out.get('entity','')}",
            rule_ids=out.get("rule_ids", []),
        )
        db.add(rec); db.commit(); db.refresh(rec); return rec
    def should_insert(*_, **__): return True
    def dispatch_notifications(*_, **__): ...

# auth.py (optional)
require_api_key = None
auth_router = None
try:
    from auth import router as auth_router, require_api_key  # type: ignore
except Exception:
    pass

def _maybe_api_key_dep():
    if require_api_key is None: return []
    return [Depends(require_api_key)]

# =========================
# Schemas
# =========================
NonNeg = Field(ge=0.0)

class NetworkActivity(BaseModel):
    packets_per_second: float = NonNeg
    bytes_per_second: float = NonNeg
    failed_login_attempts: float = NonNeg
    outbound_connections: float = NonNeg
    entity: Optional[str] = Field(default="local", description="host/user/app identifier")

class PredictionResult(BaseModel):
    is_anomaly: bool
    score: float
    decision: float
    threshold: float = 0.0
    inference_ms: float
    risk: float
    severity: str
    rules: List[str] = []

class DetailedPrediction(BaseModel):
    is_anomaly: bool
    score: float
    decision: float
    threshold: float
    reason: Optional[str] = None
    risk: float
    severity: str
    rules: List[str] = []

class BatchNetworkActivity(BaseModel):
    items: List[NetworkActivity] = Field(..., min_length=1)

# =========================
# Metrics
# =========================
PRED_OK = Counter("pred_ok_total", "Successful predictions")
PRED_ERR = Counter("pred_err_total", "Failed predictions")
PRED_LAT = Histogram("pred_inference_ms", "Inference latency (ms)")
REQS = Counter("cyber_http_requests_total", "HTTP requests", ["path", "method", "status"])
ALERTS_CTR = Counter("cyber_alerts_total", "Alerts created", ["detector", "severity"])
INGEST_LATENCY = Histogram("cyber_ingest_seconds", "Ingest latency seconds")
WS_CLIENTS: Dict[str, List[WebSocket]] = {}
MODEL_LOADED = Gauge("cyber_model_loaded", "1 if model is loaded, else 0")

# =========================
# Risk helpers
# =========================
def _severity_from_risk(r: float) -> str:
    if r >= 0.8: return "P1"
    if r >= 0.6: return "P2"
    return "P3"

def _risk(decision: float, rule_s: float, asset_crit: float = 0.5) -> float:
    # map decision -> 0..1 (lower decision => higher risk), blend with rules & asset criticality
    from math import exp
    ml = 1.0 / (1.0 + exp(max(-8.0, min(8.0, decision * 8))))
    ml = 1.0 - ml
    return max(0.0, min(1.0, 0.6 * ml + 0.3 * rule_s + 0.1 * asset_crit))

def _to_row(a: NetworkActivity):
    return [
        float(a.packets_per_second),
        float(a.bytes_per_second),
        float(a.failed_login_attempts),
        float(a.outbound_connections),
    ]

# =========================
# Model loading (with stub fallback)
# =========================
class _StubModel:
    """Fallback if model.joblib is missing. Produces reasonable signals."""
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        # positive ~ normal, negative ~ anomaly
        # heuristic: high fails/outs lower the decision
        pps = X[:,0]; bps = X[:,1]; fails = X[:,2]; outs = X[:,3]
        val = (bps/1e6 + pps/1e4) - (fails*0.8 + outs*0.05 + 10.0)
        return val
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        # higher ≈ more normal
        pps = X[:,0]; bps = X[:,1]; fails = X[:,2]; outs = X[:,3]
        return (bps/1e6 + pps/1e4) - (fails*0.2 + outs*0.02)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model
    model = None
    try:
        model = joblib.load(MODEL_PATH)
        LOGGER.info("Loaded model from %s", MODEL_PATH)
        MODEL_LOADED.set(1)
    except Exception as exc:
        LOGGER.warning("Model load failed (%s). Using stub model.", exc)
        model = _StubModel()
        MODEL_LOADED.set(0)
    app.state.model = model
    yield

# =========================
# FastAPI app
# =========================
app = FastAPI(
    title="AI-Driven Cybersecurity Threat Detection API",
    version="1.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request metrics
@app.middleware("http")
async def log_and_count(req: Request, call_next):
    try:
        resp = await call_next(req)
    except Exception:
        REQS.labels(req.url.path, req.method, "500").inc()
        raise
    REQS.labels(req.url.path, req.method, str(resp.status_code)).inc()
    return resp

if auth_router is not None:
    app.include_router(auth_router)

def _ensure_model():
    if app.state.model is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded.")
    return app.state.model

def _persist_and_alert(
    db: SessionType,
    payload: NetworkActivity,
    decision: float,
    score: float,
    threshold: float,
    rules: List[str],
    risk: float,
):
    # Save prediction
    pred = Prediction(
        entity=payload.entity or "local",
        pps=payload.packets_per_second,
        bps=payload.bytes_per_second,
        fails=payload.failed_login_attempts,
        outs=payload.outbound_connections,
        decision=decision,
        score=score,
        threshold=threshold,
        is_anomaly=1 if decision < threshold else 0,
        risk=risk,
        rule_hits=rules,
    )
    db.add(pred); db.commit(); db.refresh(pred)

    # Raise alert for high risk
    sev = _severity_from_risk(risk)
    if risk >= 0.8:
        rec = Alert(
            tenant="default",
            detector="ml_threshold",
            severity=sev,
            risk=risk,
            title="High-risk anomaly",
            message="ML decision below threshold",
            entity=pred.entity,
            status="open",
            case_id=f"ml_threshold|{pred.entity}",
            rule_ids=rules,
            decision=decision,
            threshold=threshold,
            payload={"pps": pred.pps, "bps": pred.bps, "fails": pred.fails, "outs": pred.outs},
        )
        db.add(rec); db.commit()
        try:
            send_alert({
                "entity": pred.entity,
                "risk": risk,
                "severity": sev,
                "decision": decision,
                "threshold": threshold,
                "rule_ids": rules,
            })
        except Exception as e:
            LOGGER.warning("send_alert failed: %s", e)

        # Push to WS subscribers
        for tenant, lst in list(WS_CLIENTS.items()):
            for ws in list(lst):
                try:
                    import asyncio
                    asyncio.create_task(ws.send_text(json.dumps({
                        "type": "alert",
                        "data": {
                            "entity": pred.entity,
                            "severity": sev,
                            "risk": risk,
                            "decision": decision,
                            "threshold": threshold,
                            "rules": rules,
                        },
                    })))
                except Exception:
                    pass

# =========================
# Routes
# =========================
@app.get("/", summary="Service summary")
def root():
    return {
        "ok": True,
        "service": "cyber-backend",
        "model_loaded": app.state.model is not None,
        "model_path": MODEL_PATH,
        "version": app.version,
        "allowed_origins": ALLOWED_ORIGINS,
        "decision_threshold": THRESHOLD,
    }

@app.get("/health", summary="Health check")
def health():
    return {"ok": True}

@app.get("/config", summary="Current configuration")
def get_config():
    return {
        "model_path": MODEL_PATH,
        "threshold_path": THRESHOLD_PATH,
        "decision_threshold": THRESHOLD,
        "log_level": LOG_LEVEL,
        "allowed_origins": ALLOWED_ORIGINS,
    }

@app.post("/config/reload-threshold", summary="Reload threshold from file")
def reload_threshold():
    global THRESHOLD
    THRESHOLD = _load_threshold()
    return {"decision_threshold": THRESHOLD}

@app.put("/config/threshold", summary="Set & persist threshold")
def set_threshold(body: dict):
    global THRESHOLD
    try:
        thr = float(body.get("decision_threshold"))
    except Exception:
        raise HTTPException(400, "Provide numeric 'decision_threshold'")
    THRESHOLD = thr
    try:
        with open(THRESHOLD_PATH, "w") as f:
            json.dump({"decision_threshold": thr}, f)
    except Exception as e:
        LOGGER.warning("Failed to write threshold file: %s", e)
    return {"decision_threshold": THRESHOLD}

@app.get("/metrics", summary="Prometheus metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

# ---------- Prediction APIs ----------
@app.post("/predict", response_model=PredictionResult, summary="Predict (threshold=0.0)")
def predict(payload: NetworkActivity, db: SessionType = Depends(get_db)):
    model = _ensure_model()
    x = np.array([_to_row(payload)], dtype=float)
    try:
        t0 = perf_counter()
        decision = float(model.decision_function(x)[0])
        score = float(model.score_samples(x)[0])
        rule_s, hits = rule_score(payload.model_dump())
        rsk = _risk(decision, rule_s)
        dur_ms = (perf_counter() - t0) * 1000.0

        PRED_OK.inc(); PRED_LAT.observe(dur_ms)
        _persist_and_alert(db, payload, decision, score, 0.0, [h.id for h in hits], rsk)
        return PredictionResult(
            is_anomaly=bool(decision < 0.0),
            score=score, decision=decision, threshold=0.0,
            inference_ms=round(dur_ms, 3),
            risk=rsk, severity=_severity_from_risk(rsk),
            rules=[h.id for h in hits],
        )
    except Exception as exc:
        PRED_ERR.inc()
        LOGGER.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")

@app.post("/predict/detailed", response_model=DetailedPrediction, summary="Predict vs calibrated threshold")
def predict_detailed(activity: NetworkActivity, db: SessionType = Depends(get_db)):
    model = _ensure_model()
    X = np.array([_to_row(activity)], dtype=float)
    try:
        decision_val = float(model.decision_function(X)[0])
        rule_s, hits = rule_score(activity.model_dump())
        rsk = _risk(decision_val, rule_s)
        _persist_and_alert(db, activity, decision_val, decision_val, THRESHOLD, [h.id for h in hits], rsk)
        return DetailedPrediction(
            is_anomaly=bool(decision_val < THRESHOLD),
            score=decision_val, decision=decision_val, threshold=THRESHOLD,
            reason=None, risk=rsk, severity=_severity_from_risk(rsk),
            rules=[h.id for h in hits],
        )
    except Exception as exc:
        LOGGER.exception("Detailed prediction failed: %s", exc)
        raise HTTPException(status_code=400, detail=f"Detailed prediction failed: {exc}")

@app.post("/predict/batch", response_model=List[DetailedPrediction], summary="Batch predictions")
def predict_batch(batch: BatchNetworkActivity, db: SessionType = Depends(get_db)):
    model = _ensure_model()
    X = np.array([_to_row(i) for i in batch.items], dtype=float)
    outs: List[DetailedPrediction] = []
    try:
        decisions = model.decision_function(X)
        for i, d in enumerate(decisions):
            d = float(d)
            e = batch.items[i]
            rule_s, hits = rule_score(e.model_dump())
            rsk = _risk(d, rule_s)
            _persist_and_alert(db, e, d, d, THRESHOLD, [h.id for h in hits], rsk)
            outs.append(DetailedPrediction(
                is_anomaly=bool(d < THRESHOLD),
                score=d, decision=d, threshold=THRESHOLD,
                reason=None, risk=rsk, severity=_severity_from_risk(rsk),
                rules=[h.id for h in hits],
            ))
        return outs
    except Exception as exc:
        LOGGER.exception("Batch prediction failed: %s", exc)
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {exc}")

@app.post("/predict/csv", summary="CSV in -> CSV out with predictions")
async def predict_csv(
    file: UploadFile = File(...),
    use_detailed: bool = True,
    entity_col: Optional[str] = None,
    db: SessionType = Depends(get_db),
):
    content = (await file.read()).decode("utf-8", errors="ignore")
    df = pd.read_csv(StringIO(content))

    req_cols = ["packets_per_second","bytes_per_second","failed_login_attempts","outbound_connections"]
    for c in req_cols:
        if c not in df.columns:
            raise HTTPException(400, f"Missing required column: {c}")

    ent = df[entity_col].astype(str).fillna("batch") if (entity_col and entity_col in df.columns) else "batch"

    X = df[req_cols].astype(float).values
    model = _ensure_model()
    decisions = model.decision_function(X)
    scores = model.score_samples(X)

    rules_list, risks, sevs, flags = [], [], [], []

    for i, d in enumerate(decisions):
        feat = {
          "packets_per_second": float(df.iloc[i]["packets_per_second"]),
          "bytes_per_second":   float(df.iloc[i]["bytes_per_second"]),
          "failed_login_attempts": float(df.iloc[i]["failed_login_attempts"]),
          "outbound_connections":  float(df.iloc[i]["outbound_connections"]),
          "entity": (ent[i] if isinstance(ent, pd.Series) else ent),
        }
        rscore, hits = rule_score(feat)
        rsk = _risk(float(d), rscore)
        sev = _severity_from_risk(rsk)
        thr = THRESHOLD if use_detailed else 0.0
        is_anom = float(d) < thr

        _persist_and_alert(
            db, NetworkActivity(**feat), float(d), float(scores[i]),
            thr, [h.id for h in hits], rsk
        )

        rules_list.append(",".join([h.id for h in hits]))
        risks.append(rsk); sevs.append(sev); flags.append(is_anom)

    df["decision"] = decisions
    df["score"] = scores
    df["threshold"] = THRESHOLD if use_detailed else 0.0
    df["risk"] = risks
    df["severity"] = sevs
    df["is_anomaly"] = flags
    df["rules"] = rules_list

    out = StringIO()
    df.to_csv(out, index=False)
    out.seek(0)
    return StreamingResponse(
        iter([out.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="predictions_{file.filename}"'}
    )

# ---------- Alerts API ----------
@app.get("/alerts", summary="List alerts")
def list_alerts(
    db: SessionType = Depends(get_db),
    tenant: str = Query("default"),
    severity: Optional[str] = None,
    detector: Optional[str] = None,
    limit: int = 200,
):
    rows = db.query(Alert).filter(Alert.tenant == tenant).order_by(Alert.created_at.desc()).limit(max(1, min(1000, limit)))
    if severity:
        rows = rows.filter(Alert.severity == severity)
    if detector:
        rows = rows.filter(Alert.detector == detector)
    rows = rows.all()
    return [{
        "id": a.id, "case_id": a.case_id, "detector": a.detector, "severity": a.severity, "risk": a.risk,
        "title": a.title, "message": a.message, "entity": a.entity, "created_at": a.created_at.isoformat()
    } for a in rows]

@app.post("/alerts/{alert_id}/ack", dependencies=_maybe_api_key_dep(), summary="Acknowledge alert")
def ack_alert(alert_id: int, db: SessionType = Depends(get_db)):
    a = db.get(Alert, alert_id)
    if not a: raise HTTPException(status_code=404, detail="Not found")
    a.status = "ack"; db.commit()
    return {"ok": True}

@app.post("/alerts/{alert_id}/close", dependencies=_maybe_api_key_dep(), summary="Close alert")
def close_alert(alert_id: int, db: SessionType = Depends(get_db)):
    a = db.get(Alert, alert_id)
    if not a: raise HTTPException(status_code=404, detail="Not found")
    a.status = "closed"; db.commit()
    return {"ok": True}

# ---------- Ingest (detectors) ----------
@app.post("/ingest", dependencies=_maybe_api_key_dep(), summary="Unified detector ingest")
@INGEST_LATENCY.time()
def ingest_event(
    event: Dict[str, Any],
    db: SessionType = Depends(get_db),
    tenant: str = Query("default"),
):
    """
    Example payloads:
    - network: {"source":"network","host":"web01","outbound_bps":70000000,"unique_dests_5m":120,"geo":"RU"}
    - auth:    {"source":"auth","user":"alice","geo":"SG","last_geo":"NYC","minutes_since_last_login":30,"geo_distance_km":15300}
    - email:   {"source":"email","recipient":"ap@corp.com","email_subject":"URGENT wire update","display_name_domain_mismatch":true,"first_time_sender":true}
    - cloud:   {"source":"cloud","bucket_public":true,"api_cors":"*","admin_without_mfa":true,"resource":"s3://corp-pii"}
    """
    t0 = perf_counter()
    out = run_detectors(tenant, event)
    if out:
        if should_insert(db, out):
            rec = insert_alert(db, out)
            if rec is not None:
                ALERTS_CTR.labels(rec.detector or "detector", rec.severity or "P2").inc()
                # Push to WS listeners for this tenant
                for ws in list(WS_CLIENTS.get(tenant, [])):
                    try:
                        import asyncio
                        asyncio.create_task(ws.send_text(json.dumps({
                            "type": "alert",
                            "data": {
                                "id": rec.id, "detector": rec.detector, "severity": rec.severity, "risk": rec.risk,
                                "title": rec.title, "message": rec.message, "entity": rec.entity,
                                "created_at": rec.created_at.isoformat()
                            }
                        })))
                    except Exception:
                        pass
                dispatch_notifications(rec)
        return {"detected": True, **{k: out.get(k) for k in ("detector","risk","severity")}}
    return {"detected": False, "elapsed_ms": round((perf_counter()-t0)*1000.0, 3)}

# ---------- WebSockets ----------
@app.websocket("/ws")
async def ws_predict(ws: WebSocket):
    """
    Accepts:
      - {"type":"ping"} -> {"type":"pong"}
      - NetworkActivity JSON -> emits:
          * {"type":"prediction","payload":{...}} (structured)
          * legacy flat JSON for older clients
    """
    await ws.accept()
    await ws.send_text(json.dumps({"type": "hello", "message": "connected"}))
    try:
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except Exception:
                await ws.send_text(json.dumps({"type": "error", "message": "invalid JSON"}))
                continue
            if isinstance(data, dict) and data.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"})); continue
            try:
                na = NetworkActivity(**data)
            except Exception as e:
                await ws.send_text(json.dumps({"type": "error", "message": f"bad payload: {e}"}))
                continue
            try:
                model = _ensure_model()
                x = np.array([_to_row(na)], dtype=float)
                decision = float(model.decision_function(x)[0])
                rule_s, hits = rule_score(na.model_dump())
                rsk = _risk(decision, rule_s)
                is_anom = bool(decision < THRESHOLD)
            except HTTPException:
                await ws.send_text(json.dumps({"type": "error", "message": "model not loaded"})); continue
            except Exception as e:
                await ws.send_text(json.dumps({"type": "error", "message": f"scoring failed: {e}"})); continue

            now_ts = __import__("time").time()
            rule_ids = [h.id for h in hits]

            await ws.send_text(json.dumps({
                "type": "prediction",
                "payload": {
                    "entity": na.entity or "local",
                    "is_anomaly": is_anom,
                    "decision": decision,
                    "threshold": THRESHOLD,
                    "risk": rsk,
                    "severity": _severity_from_risk(rsk),
                    "rules": rule_ids,
                    "ts": now_ts,
                    "input": data,
                },
            }))
            await ws.send_text(json.dumps({
                "entity": na.entity or "local",
                "is_anomaly": is_anom,
                "decision": decision,
                "threshold": THRESHOLD,
                "risk": rsk,
                "severity": _severity_from_risk(rsk),
                "rules": rule_ids,
            }))
    except WebSocketDisconnect:
        return

@app.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket, tenant: str = "default"):
    await ws.accept()
    WS_CLIENTS.setdefault(tenant, []).append(ws)
    try:
        while True:
            _ = await ws.receive_text()
    except WebSocketDisconnect:
        WS_CLIENTS[tenant].remove(ws)

# ---------- Compliance Reports ----------
@app.get("/reports/hipaa")
def hipaa_report(tenant: str = Query("default"), db: SessionType = Depends(get_db)):
    p1 = db.query(Alert).filter(Alert.tenant==tenant, Alert.severity=="P1").count()
    p2 = db.query(Alert).filter(Alert.tenant==tenant, Alert.severity=="P2").count()
    findings = []
    if p1 > 0: findings.append("High-severity security incidents detected")
    return {"ok": True, "tenant": tenant, "summary": {"p1": p1, "p2": p2, "findings": findings}}

@app.get("/reports/pci")
def pci_report(tenant: str = Query("default"), db: SessionType = Depends(get_db)):
    p1 = db.query(Alert).filter(Alert.tenant==tenant, Alert.severity=="P1").count()
    return {"ok": True, "tenant": tenant, "summary": {"p1": p1, "scope_assets": 0}}

try:
    from weasyprint import HTML as _HTML  # optional PDF export
except Exception:
    _HTML = None

@app.get("/reports/export")
def export_report(
    tenant: str = Query("default"),
    kind: str = Query("hipaa"),
    fmt: str = Query("html"),   # "html" or "pdf"
    db: SessionType = Depends(get_db),
):
    p1 = db.query(Alert).filter(Alert.tenant==tenant, Alert.severity=="P1").count()
    p2 = db.query(Alert).filter(Alert.tenant==tenant, Alert.severity=="P2").count()
    rows = db.query(Alert).filter(Alert.tenant==tenant).order_by(Alert.created_at.desc()).limit(50).all()
    alerts = [{
        "created_at": r.created_at.isoformat(timespec="seconds"),
        "detector": r.detector, "severity": r.severity, "risk": r.risk,
        "entity": r.entity, "title": r.title
    } for r in rows]
    data = {"p1": p1, "p2": p2, "findings": (["High-severity incidents present"] if p1>0 else [])}

    tmpl_path = "templates/compliance_report.html.j2"
    if os.path.exists(tmpl_path):
        tmpl_text = open(tmpl_path, "r", encoding="utf-8").read()
    else:
        tmpl_text = """<!doctype html><html><head><meta charset="utf-8"/>
        <title>{{ title }}</title>
        <style>body{font-family:system-ui,Segoe UI,Roboto,Arial;margin:24px}
        table{border-collapse:collapse;width:100%}th,td{border:1px solid #ddd;padding:8px}</style>
        </head><body>
        <h1>{{ title }}</h1><p>Tenant: {{ tenant }} • Generated: {{ generated }}</p>
        <h2>Summary</h2><ul><li>P1: {{ summary.p1 }}</li><li>P2: {{ summary.p2 }}</li></ul>
        {% if findings %}<h2>Findings</h2><ul>{% for f in findings %}<li>{{ f }}</li>{% endfor %}</ul>{% endif %}
        <h2>Recent Alerts</h2>
        <table><thead><tr><th>Time</th><th>Detector</th><th>Severity</th><th>Risk</th><th>Entity</th><th>Title</th></tr></thead>
        <tbody>{% for a in alerts %}<tr><td>{{ a.created_at }}</td><td>{{ a.detector }}</td><td>{{ a.severity }}</td>
        <td>{{ "%.2f"|format(a.risk) }}</td><td>{{ a.entity }}</td><td>{{ a.title }}</td></tr>{% endfor %}</tbody></table>
        </body></html>"""
    html = Template(tmpl_text).render(
        title=f"{kind.upper()} Compliance Summary",
        tenant=tenant,
        generated=datetime.utcnow().isoformat(timespec="seconds")+"Z",
        summary=data, findings=data.get("findings", []), alerts=alerts
    )
    if fmt == "pdf" and _HTML is not None:
        pdf = _HTML(string=html).write_pdf()
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename=\"{kind}_{tenant}.pdf\"'})
    return HTMLResponse(html)

# ---------- Entrypoint ----------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )
