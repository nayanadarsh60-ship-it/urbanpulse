"""Clean, deduplicate, and treat missing values across smart-city datasets."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from config.settings import PROCESSED_DATA_DIR


def _season_from_month(month: int) -> str:
    """Map calendar month (1-12) to a standard seasonal label."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def clean_timeseries_data(
    df: pd.DataFrame,
    domain: str,
    numeric_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean traffic, air_quality, or weather DataFrame and return (cleaned_df, audit_summary)."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower() for col in cleaned.columns]

    initial_rows = len(cleaned)
    duplicates_removed = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    if "timestamp" in cleaned.columns:
        cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce")
        invalid_ts = int(cleaned["timestamp"].isna().sum())
        cleaned = cleaned.dropna(subset=["timestamp"]).reset_index(drop=True)
    else:
        invalid_ts = 0

    if "city" in cleaned.columns:
        cleaned["city"] = cleaned["city"].astype(str).str.strip()

    if numeric_cols is None:
        exclude = {"timestamp", "city", "location", "day_name", "season", "data_source"}
        numeric_cols = [
            col for col in cleaned.columns
            if col not in exclude and pd.api.types.is_numeric_dtype(cleaned[col])
        ]

    missing_before = int(cleaned[numeric_cols].isna().sum().sum()) if numeric_cols else 0

    # Enforce physical non-negativity on standard measurements
    non_negative_cols = [
        c for c in [
            "vehicle_count", "avg_speed_kmh", "congestion_index",
            "aqi", "pm25", "pm10", "no2", "so2", "co", "rainfall_mm"
        ]
        if c in cleaned.columns
    ]
    for col in non_negative_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        cleaned.loc[cleaned[col] < 0, col] = np.nan

    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "timestamp" in cleaned.columns:
        sort_cols = ["city", "timestamp"] if "city" in cleaned.columns else ["timestamp"]
        cleaned = cleaned.sort_values(sort_cols).reset_index(drop=True)

    for col in numeric_cols:
        if "city" in cleaned.columns:
            cleaned[col] = cleaned.groupby("city")[col].transform(
                lambda s: s.interpolate(method="linear", limit_direction="both")
            )
        if cleaned[col].isna().any():
            median_val = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(0.0 if pd.isna(median_val) else float(median_val))

    if "timestamp" in cleaned.columns:
        cleaned["hour"] = cleaned["timestamp"].dt.hour
        cleaned["day_of_week"] = cleaned["timestamp"].dt.day_of_week
        cleaned["day_name"] = cleaned["timestamp"].dt.day_name()
        cleaned["month"] = cleaned["timestamp"].dt.month
        cleaned["season"] = cleaned["month"].map(_season_from_month)
        if "is_weekend" not in cleaned.columns:
            cleaned["is_weekend"] = cleaned["day_of_week"] >= 5

    missing_after = int(cleaned[numeric_cols].isna().sum().sum()) if numeric_cols else 0

    audit = {
        "domain": domain,
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "invalid_timestamps_removed": invalid_ts,
        "missing_values_treated": max(0, missing_before - missing_after),
        "missing_values_remaining": missing_after,
        "final_rows": len(cleaned),
    }
    return cleaned, audit


def clean_population_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean yearly population dataset and return (cleaned_df, audit_summary)."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower() for col in cleaned.columns]

    initial_rows = len(cleaned)
    duplicates_removed = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    if "city" in cleaned.columns:
        cleaned["city"] = cleaned["city"].astype(str).str.strip()

    for col in ["year", "population", "area_sq_km", "population_density_per_sq_km", "urbanization_rate_pct"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            if col != "year":
                cleaned.loc[cleaned[col] < 0, col] = np.nan

    if "year" in cleaned.columns:
        cleaned = cleaned.dropna(subset=["year"]).copy()
        cleaned["year"] = cleaned["year"].astype(int)

    for col in ["population", "population_density_per_sq_km", "urbanization_rate_pct"]:
        if col in cleaned.columns and cleaned[col].isna().any():
            med = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(0.0 if pd.isna(med) else float(med))

    if "city" in cleaned.columns and "year" in cleaned.columns:
        cleaned = cleaned.sort_values(["city", "year"]).reset_index(drop=True)
        if "population" in cleaned.columns:
            cleaned["pop_growth_pct"] = (
                cleaned.groupby("city")["population"].pct_change().mul(100.0).round(2).fillna(0.0)
            )

    audit = {
        "domain": "population",
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "invalid_timestamps_removed": 0,
        "missing_values_treated": 0,
        "missing_values_remaining": 0,
        "final_rows": len(cleaned),
    }
    return cleaned, audit


def save_processed_csv(df: pd.DataFrame, filename: str, output_dir: Path = PROCESSED_DATA_DIR) -> Path:
    """Save a cleaned DataFrame to data/processed/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / filename
    df.to_csv(out_path, index=False)
    return out_path
