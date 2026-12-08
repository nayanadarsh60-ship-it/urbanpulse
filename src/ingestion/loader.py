"""Load CSV datasets cleanly and validate required columns."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS: dict[str, set[str]] = {
    "traffic": {"timestamp", "city", "vehicle_count"},
    "air_quality": {"timestamp", "city", "aqi"},
    "weather": {"timestamp", "city", "temperature_c"},
    "population": {"year", "city", "population"},
}


class DatasetLoadError(Exception):
    """Raised when a dataset file is missing, unreadable, or lacks required columns."""


def load_csv_dataset(file_path: Path, domain: str | None = None) -> pd.DataFrame:
    """Read a CSV file into a DataFrame and validate expected columns if domain is provided."""
    if not file_path.exists():
        raise DatasetLoadError(f"Dataset file not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        raise DatasetLoadError(f"Failed to read CSV '{file_path}': {exc}") from exc

    if df.empty:
        raise DatasetLoadError(f"Dataset '{file_path}' is empty.")

    if domain is not None:
        required = REQUIRED_COLUMNS.get(domain)
        if required is None:
            raise DatasetLoadError(f"Unknown domain '{domain}'. Expected one of {list(REQUIRED_COLUMNS)}.")
        missing = required - set(df.columns)
        if missing:
            raise DatasetLoadError(
                f"Dataset '{file_path}' for domain '{domain}' is missing columns: {sorted(missing)}"
            )

    return df
