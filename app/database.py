"""SQLAlchemy connection and query helpers for explicitly configured PostgreSQL mode."""
from decimal import Decimal
from datetime import date, datetime
from flask import current_app
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.engine import make_url as parse_database_url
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

def normalize_database_url(url):
    """Select the installed Psycopg 3 driver for standard PostgreSQL URLs."""
    parsed=parse_database_url(url)
    if parsed.drivername in ("postgres", "postgresql"):
        return parsed.set(drivername="postgresql+psycopg")
    return parsed

def make_engine(url):
    if not url: return None
    normalized=normalize_database_url(url)
    if normalized.get_backend_name()=="sqlite":
        return create_engine(normalized,connect_args={"check_same_thread":False},poolclass=StaticPool)
    return create_engine(normalized,pool_pre_ping=True,pool_size=5,max_overflow=2,pool_recycle=1800,connect_args={"connect_timeout":5})
