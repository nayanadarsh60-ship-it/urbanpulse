"""Visualization builders for UrbanPulse using Plotly, Matplotlib, and Seaborn."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns


def plot_hourly_traffic(hourly_df: pd.DataFrame) -> go.Figure:
    """Create an interactive hourly traffic volume chart."""
    fig = px.line(
        hourly_df,
        x="hour",
        y="avg_vehicles",
        markers=True,
        title="Average Hourly Traffic Volume (Peak Hour Analysis)",
        labels={"hour": "Hour of Day (0-23)", "avg_vehicles": "Average Vehicles"},
    )
    fig.update_layout(template="plotly_white", hovermode="x unified")
    return fig


def plot_weekday_weekend_traffic(day_df: pd.DataFrame) -> go.Figure:
    """Create a bar chart comparing weekday vs. weekend average traffic."""
    fig = px.bar(
        day_df,
        x="period",
        y="avg_vehicles",
        color="period",
        text_auto=".1f",
        title="Weekday vs. Weekend Average Traffic",
        labels={"period": "Day Type", "avg_vehicles": "Average Vehicles"},
    )
    fig.update_layout(template="plotly_white", showlegend=False)
    return fig


def plot_city_aqi_comparison(city_aqi_df: pd.DataFrame) -> go.Figure:
    """Create a horizontal or vertical bar chart comparing average AQI across cities."""
    y_col = "aqi" if "aqi" in city_aqi_df.columns else city_aqi_df.columns[1]
    fig = px.bar(
        city_aqi_df,
        x="city",
        y=y_col,
        color="city",
        text_auto=".1f",
        title="Average AQI Comparison Across Cities",
        labels={"city": "City", y_col: "Average AQI"},
    )
    fig.update_layout(template="plotly_white", showlegend=False)
    return fig


def plot_weather_trends(weather_df: pd.DataFrame) -> go.Figure:
    """Plot daily average temperature across cities over time."""
    temp_df = weather_df.copy()
    temp_df["date"] = pd.to_datetime(temp_df["timestamp"]).dt.date
    daily = temp_df.groupby(["date", "city"], as_index=False)["temperature_c"].mean()
    fig = px.line(
        daily,
        x="date",
        y="temperature_c",
        color="city",
        title="Daily Average Temperature Trends Across Cities",
        labels={"date": "Date", "temperature_c": "Temperature (°C)", "city": "City"},
    )
    fig.update_layout(template="plotly_white", hovermode="x unified")
    return fig


def plot_population_trends(pop_df: pd.DataFrame) -> go.Figure:
    """Plot yearly population growth across cities."""
    fig = px.line(
        pop_df,
        x="year",
        y="population",
        color="city",
        markers=True,
        title="Population Trajectory by City",
        labels={"year": "Year", "population": "Population", "city": "City"},
    )
    fig.update_layout(template="plotly_white", hovermode="x unified")
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, title: str = "Feature Correlation Matrix") -> plt.Figure:
    """Render a static Matplotlib/Seaborn correlation heatmap figure."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig
