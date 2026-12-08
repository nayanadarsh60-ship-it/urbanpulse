"""Exploratory Data Analysis (EDA) functions for UrbanPulse smart-city domains."""

from __future__ import annotations

import pandas as pd


def numeric_summary(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Return count, mean, std, min, 25%, 50%, 75%, and max for numeric columns."""
    if cols is None:
        cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    valid_cols = [c for c in cols if c in df.columns]
    if not valid_cols:
        return pd.DataFrame()
    desc = df[valid_cols].describe().T
    return desc[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)


def analyze_traffic_eda(df: pd.DataFrame) -> dict[str, pd.DataFrame | int | float]:
    """Generate traffic summaries: overall stats, hourly peaks, weekday vs weekend, and locations."""
    hourly = (
        df.groupby("hour", as_index=False)["vehicle_count"]
        .agg(avg_vehicles="mean", median_vehicles="median", observations="count")
        .sort_values("hour")
    )
    hourly["avg_vehicles"] = hourly["avg_vehicles"].round(1)
    hourly["median_vehicles"] = hourly["median_vehicles"].round(1)

    peak_row = hourly.loc[hourly["avg_vehicles"].idxmax()] if not hourly.empty else None
    peak_hour = int(peak_row["hour"]) if peak_row is not None else -1
    peak_avg_vehicles = float(peak_row["avg_vehicles"]) if peak_row is not None else 0.0

    day_type = (
        df.groupby("is_weekend", as_index=False)
        .agg(
            avg_vehicles=("vehicle_count", "mean"),
            avg_speed_kmh=("avg_speed_kmh", "mean") if "avg_speed_kmh" in df.columns else ("vehicle_count", "count"),
            avg_congestion=("congestion_index", "mean") if "congestion_index" in df.columns else ("vehicle_count", "count"),
            records=("vehicle_count", "count"),
        )
    )
    day_type["period"] = day_type["is_weekend"].map({False: "Weekday", True: "Weekend"})
    day_type["avg_vehicles"] = day_type["avg_vehicles"].round(1)
    if "avg_speed_kmh" in df.columns:
        day_type["avg_speed_kmh"] = day_type["avg_speed_kmh"].round(2)
    if "congestion_index" in df.columns:
        day_type["avg_congestion"] = day_type["avg_congestion"].round(2)

    if "location" in df.columns:
        by_location = (
            df.groupby(["city", "location"], as_index=False)["vehicle_count"]
            .agg(avg_vehicles="mean", max_vehicles="max", observations="count")
            .sort_values("avg_vehicles", ascending=False)
        )
        by_location["avg_vehicles"] = by_location["avg_vehicles"].round(1)
        by_location["max_vehicles"] = by_location["max_vehicles"].round(1)
    else:
        by_location = pd.DataFrame()

    return {
        "summary": numeric_summary(df, [c for c in ["vehicle_count", "avg_speed_kmh", "congestion_index"] if c in df.columns]),
        "hourly": hourly,
        "weekday_vs_weekend": day_type,
        "by_location": by_location,
        "peak_hour": peak_hour,
        "peak_avg_vehicles": peak_avg_vehicles,
    }


def analyze_air_quality_eda(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Generate AQI and pollutant summaries across cities and seasons."""
    pollutant_cols = [c for c in ["aqi", "pm25", "pm10", "no2", "so2", "co"] if c in df.columns]

    by_city = (
        df.groupby("city", as_index=False)[pollutant_cols]
        .mean()
        .round(2)
        .sort_values("aqi", ascending=False)
        if "aqi" in pollutant_cols
        else df.groupby("city", as_index=False)[pollutant_cols].mean().round(2)
    )

    by_season = (
        df.groupby(["season", "city"], as_index=False)[pollutant_cols]
        .mean()
        .round(2)
        if "season" in df.columns
        else pd.DataFrame()
    )

    return {
        "summary": numeric_summary(df, pollutant_cols),
        "by_city": by_city,
        "by_season": by_season,
    }


def analyze_weather_eda(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Generate weather summaries across cities and seasons."""
    weather_cols = [c for c in ["temperature_c", "humidity_pct", "rainfall_mm"] if c in df.columns]

    by_city = (
        df.groupby("city", as_index=False)
        .agg(
            avg_temp_c=("temperature_c", "mean") if "temperature_c" in df.columns else ("city", "count"),
            avg_humidity_pct=("humidity_pct", "mean") if "humidity_pct" in df.columns else ("city", "count"),
            total_rainfall_mm=("rainfall_mm", "sum") if "rainfall_mm" in df.columns else ("city", "count"),
        )
        .round(2)
    )

    by_season = (
        df.groupby(["season", "city"], as_index=False)[weather_cols]
        .mean()
        .round(2)
        if "season" in df.columns
        else pd.DataFrame()
    )

    return {
        "summary": numeric_summary(df, weather_cols),
        "by_city": by_city,
        "by_season": by_season,
    }


def analyze_population_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize population, density, urbanization rate, and growth across cities and years."""
    cols = [
        c for c in [
            "city", "year", "population", "area_sq_km",
            "population_density_per_sq_km", "urbanization_rate_pct", "pop_growth_pct"
        ]
        if c in df.columns
    ]
    out = df[cols].copy()
    if {"city", "year"}.issubset(out.columns):
        out = out.sort_values(["city", "year"]).reset_index(drop=True)
    return out
