"""SQLAlchemy connection and query helpers for explicitly configured PostgreSQL mode."""
from decimal import Decimal
from datetime import date, datetime
from flask import current_app
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import StaticPool

class DatabaseUnavailable(RuntimeError): pass

def engine():
    configured=current_app.extensions.get("bdi_engine")
    if configured is None:
        raise DatabaseUnavailable("PostgreSQL mode is selected but DATABASE_URL is not configured.")
    return configured

def query(sql,params=None):
    try:
        with engine().connect() as conn:
            return [dict(row) for row in conn.execute(text(sql),params or {}).mappings()]
    except SQLAlchemyError as exc:
        raise DatabaseUnavailable("Configured PostgreSQL database is unavailable or its schema is not initialized.") from exc

def one(sql,params=None):
    rows=query(sql,params)
    return rows[0] if rows else None

def serializable(value):
    if isinstance(value,Decimal): return float(value)
    if isinstance(value,(date,datetime)): return value.isoformat()
    return value

def clean(rows):
    return [{k:serializable(v) for k,v in row.items()} for row in rows]

def make_engine(url):
    if not url: return None
    if url.startswith("sqlite://"):
        return create_engine(url,connect_args={"check_same_thread":False},poolclass=StaticPool)
    return create_engine(url,pool_pre_ping=True,pool_size=5,max_overflow=2,pool_recycle=1800,connect_args={"connect_timeout":5})
