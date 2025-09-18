# models.py
from sqlalchemy.orm import declarative_base
from sqlalchemy import Column, Integer, String, Float, DateTime, JSON
from datetime import datetime

Base = declarative_base()

class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    entity = Column(String)
    pps = Column(Float); bps = Column(Float); fails = Column(Float); outs = Column(Float)
    decision = Column(Float); score = Column(Float); threshold = Column(Float)
    is_anomaly = Column(Integer)
    risk = Column(Float)
    rule_hits = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True)
    tenant = Column(String, default="default")
    detector = Column(String); severity = Column(String); risk = Column(Float)
    title = Column(String); message = Column(String); entity = Column(String)
    status = Column(String, default="open")  # open/ack/closed
    case_id = Column(String)
    rule_ids = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
