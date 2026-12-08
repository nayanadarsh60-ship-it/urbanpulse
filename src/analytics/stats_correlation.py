"""Correlation analysis and classical statistical tests for UrbanPulse."""

from __future__ import annotations

import pandas as pd
from scipy import stats


def compute_correlation_matrix(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute correlation matrix using Pearson or Spearman rank correlation."""
    if cols is None:
        cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    valid = [c for c in cols if c in df.columns]
    if len(valid) < 2:
        return pd.DataFrame()
    return df[valid].corr(method=method).round(3)


def merge_smart_city_datasets(
    traffic_df: pd.DataFrame,
    air_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    pop_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate hourly traffic/air/weather by (city, timestamp) and merge for cross-domain analysis."""
    t_agg = (
        traffic_df.groupby(["city", "timestamp"], as_index=False)
        .agg(
            vehicle_count=("vehicle_count", "mean"),
            avg_speed_kmh=("avg_speed_kmh", "mean") if "avg_speed_kmh" in traffic_df.columns else ("vehicle_count", "count"),
            congestion_index=("congestion_index", "mean") if "congestion_index" in traffic_df.columns else ("vehicle_count", "count"),
        )
    )
    a_cols = [c for c in ["aqi", "pm25", "pm10", "no2", "so2", "co"] if c in air_df.columns]
    a_agg = air_df.groupby(["city", "timestamp"], as_index=False)[a_cols].mean()

    w_cols = [c for c in ["temperature_c", "humidity_pct", "rainfall_mm"] if c in weather_df.columns]
    w_agg = weather_df.groupby(["city", "timestamp"], as_index=False)[w_cols].mean()

    merged = t_agg.merge(a_agg, on=["city", "timestamp"], how="inner").merge(
        w_agg, on=["city", "timestamp"], how="inner"
    )

    if pop_df is not None and {"city", "year", "population"}.issubset(pop_df.columns):
        merged["year"] = pd.to_datetime(merged["timestamp"]).dt.year
        p_latest = (
            pop_df.sort_values("year")
            .groupby("city", as_index=False)
            .last()[["city", "population", "population_density_per_sq_km", "urbanization_rate_pct"]]
        )
        merged = merged.merge(p_latest, on="city", how="left")

    return merged.round(2)


def weekday_vs_weekend_ttest(df: pd.DataFrame, metric: str = "vehicle_count") -> dict[str, float | bool | str]:
    """Run an independent two-sample t-test comparing weekday vs weekend values of `metric`."""
    if "is_weekend" not in df.columns or metric not in df.columns:
        return {"error": "Missing required columns for t-test."}

    weekday_vals = df.loc[~df["is_weekend"].astype(bool), metric].dropna()
    weekend_vals = df.loc[df["is_weekend"].astype(bool), metric].dropna()

    if len(weekday_vals) < 2 or len(weekend_vals) < 2:
        return {"error": "Insufficient samples in weekday or weekend group."}

    t_stat, p_val = stats.ttest_ind(weekday_vals, weekend_vals, equal_var=False)
    return {
        "metric": metric,
        "weekday_mean": round(float(weekday_vals.mean()), 2),
        "weekend_mean": round(float(weekend_vals.mean()), 2),
        "t_statistic": round(float(t_stat), 4),
        "p_value": float(p_val),
        "significant_at_0_05": bool(p_val < 0.05),
    }


def city_anova_test(df: pd.DataFrame, metric: str = "aqi") -> dict[str, float | bool | str]:
    """Run one-way ANOVA across cities to test whether group means differ significantly."""
    if "city" not in df.columns or metric not in df.columns:
        return {"error": "Missing required columns for ANOVA."}

    groups = [grp[metric].dropna().values for _, grp in df.groupby("city") if len(grp[metric].dropna()) >= 2]
    if len(groups) < 2:
        return {"error": "Need at least 2 cities with observations for ANOVA."}

    f_stat, p_val = stats.f_oneway(*groups)
    return {
        "metric": metric,
        "cities_tested": len(groups),
        "f_statistic": round(float(f_stat), 4),
        "p_value": float(p_val),
        "significant_at_0_05": bool(p_val < 0.05),
    }
