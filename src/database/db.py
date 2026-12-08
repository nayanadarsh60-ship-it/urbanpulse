"""Database persistence and query helpers for UrbanPulse (SQLite / PostgreSQL)."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from config.settings import DATABASE_URL

TABLE_MAP: dict[str, str] = {
    "traffic": "traffic_records",
    "air_quality": "air_quality_records",
    "weather": "weather_records",
    "population": "population_records",
}


def get_engine(db_url: str = DATABASE_URL) -> Engine:
    """Create and return a SQLAlchemy Engine."""
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    return create_engine(db_url, connect_args=connect_args)


def save_domain_to_db(
    df: pd.DataFrame,
    domain: str,
    engine: Engine | None = None,
    if_exists: str = "replace",
) -> int:
    """Write a cleaned domain DataFrame to its target SQL table and return row count."""
    if domain not in TABLE_MAP:
        raise ValueError(f"Unsupported domain '{domain}'. Expected one of {list(TABLE_MAP)}.")

    target_engine = engine or get_engine()
    table_name = TABLE_MAP[domain]

    to_write = df.copy()
    for col in to_write.columns:
        if pd.api.types.is_datetime64_any_dtype(to_write[col]):
            to_write[col] = to_write[col].dt.strftime("%Y-%m-%d %H:%M:%S")

    to_write.to_sql(table_name, con=target_engine, if_exists=if_exists, index=False)
    return len(to_write)


def read_domain_from_db(
    domain: str,
    engine: Engine | None = None,
    city: str | None = None,
) -> pd.DataFrame:
    """Read records for a domain from SQL, optionally filtered by city."""
    if domain not in TABLE_MAP:
        raise ValueError(f"Unsupported domain '{domain}'. Expected one of {list(TABLE_MAP)}.")

    target_engine = engine or get_engine()
    table_name = TABLE_MAP[domain]

    query = f"SELECT * FROM {table_name}"
    params: dict[str, str] = {}
    if city:
        query += " WHERE city = :city"
        params["city"] = city

    with target_engine.connect() as conn:
        df = pd.read_sql(text(query), conn, params=params)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df
