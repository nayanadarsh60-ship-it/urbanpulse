"""Central configuration and paths for UrbanPulse."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_DB_PATH = PROJECT_ROOT / "urbanpulse.db"
DATABASE_URL = os.getenv("URBANPULSE_DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

DEFAULT_CITIES: list[str] = [
    "Delhi",
    "Mumbai",
    "Bengaluru",
    "Chennai",
    "Pune",
    "Kolkata",
    "Hyderabad",
    "Ahmedabad",
    "Jaipur",
    "Lucknow",
]
