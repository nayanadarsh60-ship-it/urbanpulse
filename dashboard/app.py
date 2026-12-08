"""Streamlit dashboard for UrbanPulse – Smart City Data Intelligence Platform."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from config.settings import RAW_DATA_DIR, SAMPLE_DATA_DIR
from src.analytics.eda import (
    analyze_air_quality_eda,
    analyze_population_eda,
    analyze_traffic_eda,
    analyze_weather_eda,
)
from src.analytics.stats_correlation import (
    city_anova_test,
    compute_correlation_matrix,
    merge_smart_city_datasets,
    weekday_vs_weekend_ttest,
)
from src.database.db import save_domain_to_db
from src.ingestion.loader import DatasetLoadError, load_csv_dataset
from src.ingestion.sample_generator import generate_smart_city_samples
from src.processing.cleaner import (
    clean_population_data,
    clean_timeseries_data,
    save_processed_csv,
)
from src.reporting.report_generator import build_markdown_report, save_markdown_report
from src.visualization.charts import (
    plot_city_aqi_comparison,
    plot_correlation_heatmap,
    plot_hourly_traffic,
    plot_population_trends,
    plot_weather_trends,
    plot_weekday_weekend_traffic,
)

st.set_page_config(page_title="UrbanPulse – Smart City Intelligence", layout="wide")


@st.cache_data(show_spinner=False)
def load_and_clean_bundle(use_sample: bool = True) -> dict[str, pd.DataFrame]:
    base_dir = SAMPLE_DATA_DIR if use_sample else RAW_DATA_DIR
    prefix = "synthetic_" if use_sample else ""

    files = {
        "traffic": base_dir / f"{prefix}traffic_sample.csv" if use_sample else RAW_DATA_DIR / "traffic.csv",
        "air_quality": base_dir / f"{prefix}air_quality_sample.csv" if use_sample else RAW_DATA_DIR / "air_quality.csv",
        "weather": base_dir / f"{prefix}weather_sample.csv" if use_sample else RAW_DATA_DIR / "weather.csv",
        "population": base_dir / f"{prefix}population_sample.csv" if use_sample else RAW_DATA_DIR / "population.csv",
    }

    if use_sample and not all(p.exists() for p in files.values()):
        generate_smart_city_samples(output_dir=SAMPLE_DATA_DIR)

    return {
        "traffic": clean_timeseries_data(load_csv_dataset(files["traffic"], "traffic"), "traffic")[0],
        "air_quality": clean_timeseries_data(load_csv_dataset(files["air_quality"], "air_quality"), "air_quality")[0],
        "weather": clean_timeseries_data(load_csv_dataset(files["weather"], "weather"), "weather")[0],
        "population": clean_population_data(load_csv_dataset(files["population"], "population"))[0],
    }


def _filter_by_city_and_date(
    df: pd.DataFrame,
    selected_cities: list[str],
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if selected_cities and "city" in out.columns:
        out = out[out["city"].isin(selected_cities)]
    if date_range is not None and "timestamp" in out.columns and not out.empty:
        start_ts, end_ts = date_range
        out = out[(out["timestamp"] >= start_ts) & (out["timestamp"] <= end_ts)]
    return out


def main() -> None:
    st.title("UrbanPulse – Smart City Data Intelligence Platform")
    st.caption(
        "Initial Release: Data Analysis, Statistics & Visualization only (no Machine Learning models implemented yet)."
    )

    with st.sidebar:
        st.header("Controls & Filters")
        data_mode = st.radio(
            "Dataset Source",
            options=["Synthetic Sample Data (Clearly Labeled)", "Raw CSVs (data/raw/)"],
            index=0,
        )
        use_sample = data_mode.startswith("Synthetic")
        if use_sample:
            st.info("Using clearly labeled synthetic sample data (`SYNTHETIC_SAMPLE_V1`).")

    try:
        bundle = load_and_clean_bundle(use_sample=use_sample)
    except DatasetLoadError as exc:
        st.error(f"Data loading error: {exc}")
        st.stop()

    all_cities = sorted(bundle["traffic"]["city"].dropna().unique().tolist())
    selected_cities = st.sidebar.multiselect("Cities", options=all_cities, default=all_cities)

    min_dt = bundle["traffic"]["timestamp"].min()
    max_dt = bundle["traffic"]["timestamp"].max()
    chosen_dates = st.sidebar.date_input(
        "Date Range",
        value=(min_dt.date(), max_dt.date()),
        min_value=min_dt.date(),
        max_value=max_dt.date(),
    )

    date_bounds: tuple[pd.Timestamp, pd.Timestamp] | None = None
    if isinstance(chosen_dates, (list, tuple)) and len(chosen_dates) == 2:
        start_d, end_d = chosen_dates
        date_bounds = (
            pd.Timestamp(start_d),
            pd.Timestamp(end_d) + pd.Timedelta(hours=23, minutes=59, seconds=59),
        )

    t_df = _filter_by_city_and_date(bundle["traffic"], selected_cities, date_bounds)
    a_df = _filter_by_city_and_date(bundle["air_quality"], selected_cities, date_bounds)
    w_df = _filter_by_city_and_date(bundle["weather"], selected_cities, date_bounds)
    p_df = bundle["population"][bundle["population"]["city"].isin(selected_cities)].copy() if selected_cities else bundle["population"].copy()

    if t_df.empty or a_df.empty or w_df.empty:
        st.warning("No records match the selected filters. Adjust city or date range.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Cities Analysed", str(t_df["city"].nunique()))
    c2.metric("Average AQI", f"{a_df['aqi'].mean():.1f}" if "aqi" in a_df.columns else "N/A")
    c3.metric("Average Temperature", f"{w_df['temperature_c'].mean():.1f} °C" if "temperature_c" in w_df.columns else "N/A")
    c4.metric("Total Traffic Observations", f"{len(t_df):,}")

    with st.sidebar:
        st.divider()
        if st.button("Save Cleaned Data to SQLite DB"):
            for dom, frame in [("traffic", t_df), ("air_quality", a_df), ("weather", w_df), ("population", p_df)]:
                save_domain_to_db(frame, dom)
                save_processed_csv(frame, f"dashboard_{dom}.csv")
            st.success("Saved filtered cleaned tables to SQLite & data/processed/.")

    tabs = st.tabs([
        "Overview",
        "Traffic Intelligence",
        "Air Quality Intelligence",
        "Weather Intelligence",
        "Population Intelligence",
        "Smart City Analytics",
        "Reports & ML Scope",
    ])

    traffic_eda = analyze_traffic_eda(t_df)
    air_eda = analyze_air_quality_eda(a_df)
    weather_eda = analyze_weather_eda(w_df)
    pop_eda = analyze_population_eda(p_df)

    with tabs[0]:
        st.subheader("Cross-City Snapshot")
        st.plotly_chart(plot_city_aqi_comparison(air_eda["by_city"]), use_container_width=True, key="overview_aqi_chart")
        st.plotly_chart(plot_weather_trends(w_df), use_container_width=True, key="overview_weather_chart")

    with tabs[1]:
        st.subheader("Traffic Intelligence")
        st.write(f"**Peak Hour:** {traffic_eda['peak_hour']}:00 | **Peak Avg Vehicles:** {traffic_eda['peak_avg_vehicles']}")
        st.plotly_chart(plot_hourly_traffic(traffic_eda["hourly"]), use_container_width=True, key="traffic_hourly_chart")
        st.plotly_chart(plot_weekday_weekend_traffic(traffic_eda["weekday_vs_weekend"]), use_container_width=True, key="traffic_daytype_chart")
        if not traffic_eda["by_location"].empty:
            st.dataframe(traffic_eda["by_location"], use_container_width=True)

    with tabs[2]:
        st.subheader("Air Quality Intelligence")
        st.plotly_chart(plot_city_aqi_comparison(air_eda["by_city"]), use_container_width=True, key="air_city_chart")
        st.dataframe(air_eda["by_city"], use_container_width=True)
        if not air_eda["by_season"].empty:
            st.dataframe(air_eda["by_season"], use_container_width=True)

    with tabs[3]:
        st.subheader("Weather Intelligence")
        st.plotly_chart(plot_weather_trends(w_df), use_container_width=True, key="weather_trend_chart")
        st.dataframe(weather_eda["by_city"], use_container_width=True)

    with tabs[4]:
        st.subheader("Population Intelligence")
        if not pop_eda.empty:
            st.plotly_chart(plot_population_trends(pop_eda), use_container_width=True, key="pop_trend_chart")
            st.dataframe(pop_eda, use_container_width=True)

    with tabs[5]:
        st.subheader("Smart City Cross-Domain Analytics & Statistical Tests")
        merged = merge_smart_city_datasets(t_df, a_df, w_df, p_df)
        num_cols = [
            c for c in ["vehicle_count", "avg_speed_kmh", "aqi", "pm25", "no2", "temperature_c", "humidity_pct", "rainfall_mm"]
            if c in merged.columns
        ]
        corr_df = compute_correlation_matrix(merged, cols=num_cols, method="pearson")
        if not corr_df.empty:
            st.pyplot(plot_correlation_heatmap(corr_df, title="Cross-Domain Pearson Correlation"))

        col_t, col_a = st.columns(2)
        with col_t:
            st.markdown("**Weekday vs. Weekend Traffic (Welch's t-test)**")
            st.json(weekday_vs_weekend_ttest(t_df, "vehicle_count"))
        with col_a:
            st.markdown("**Cross-City AQI Comparison (One-Way ANOVA)**")
            st.json(city_anova_test(a_df, "aqi"))

    with tabs[6]:
        st.subheader("Automated Report & Future ML Architecture")
        ttest_res = weekday_vs_weekend_ttest(t_df, "vehicle_count")
        anova_res = city_anova_test(a_df, "aqi")
        report_md = build_markdown_report(
            traffic_eda, air_eda, weather_eda, ttest_res, anova_res, is_synthetic_data=use_sample
        )
        saved_path = save_markdown_report(report_md)
        st.download_button(
            label="Download Markdown Report",
            data=report_md,
            file_name="urbanpulse_report.md",
            mime="text/markdown",
        )
        st.caption(f"Saved report to `{saved_path}`")
        st.markdown(
            "**Reserved Future ML Modules (`src/future_ml/placeholders.py`):** "
            "Traffic Volume Prediction, Air Quality Prediction, Temperature Forecasting, and Anomaly Detection "
            "are intentionally not implemented in this initial Data Science & Statistics release."
        )


if __name__ == "__main__":
    main()
