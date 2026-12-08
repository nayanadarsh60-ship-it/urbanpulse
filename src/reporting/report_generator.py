"""Generate automated Markdown intelligence reports for UrbanPulse."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import pandas as pd

from config.settings import REPORTS_DIR


def build_markdown_report(
    traffic_summary: dict,
    air_summary: dict,
    weather_summary: dict,
    ttest_result: dict,
    anova_result: dict,
    is_synthetic_data: bool = True,
) -> str:
    """Build a formatted Markdown report string from analytics outputs."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data_notice = (
        "**Data Notice:** Generated from clearly labeled synthetic sample datasets (`SYNTHETIC_SAMPLE_V1`) for development and demonstration."
        if is_synthetic_data
        else "**Data Notice:** Generated from external/public datasets loaded into UrbanPulse."
    )

    lines: list[str] = [
        "# UrbanPulse – Smart City Intelligence Report",
        f"**Generated At:** {generated_at}",
        "",
        data_notice,
        "",
        "## 1. Traffic Intelligence Highlights",
        f"- **Peak Traffic Hour:** {traffic_summary.get('peak_hour', 'N/A')}:00 (Avg Vehicles: {traffic_summary.get('peak_avg_vehicles', 'N/A')})",
    ]

    day_df = traffic_summary.get("weekday_vs_weekend")
    if isinstance(day_df, pd.DataFrame) and not day_df.empty:
        for _, row in day_df.iterrows():
            lines.append(f"- **{row.get('period', 'Period')} Avg Vehicles:** {row.get('avg_vehicles', 'N/A')}")

    lines.extend([
        "",
        "## 2. Air Quality Intelligence Highlights",
    ])
    air_city_df = air_summary.get("by_city")
    if isinstance(air_city_df, pd.DataFrame) and not air_city_df.empty:
        for _, row in air_city_df.iterrows():
            lines.append(f"- **{row.get('city', 'City')}:** Avg AQI = {row.get('aqi', 'N/A')}, PM2.5 = {row.get('pm25', 'N/A')}")

    lines.extend([
        "",
        "## 3. Weather Intelligence Highlights",
    ])
    weather_city_df = weather_summary.get("by_city")
    if isinstance(weather_city_df, pd.DataFrame) and not weather_city_df.empty:
        for _, row in weather_city_df.iterrows():
            lines.append(
                f"- **{row.get('city', 'City')}:** Avg Temp = {row.get('avg_temp_c', 'N/A')} °C, "
                f"Humidity = {row.get('avg_humidity_pct', 'N/A')}%, Rainfall = {row.get('total_rainfall_mm', 'N/A')} mm"
            )

    lines.extend([
        "",
        "## 4. Statistical Hypothesis Testing",
        f"- **Weekday vs. Weekend t-test ({ttest_result.get('metric', 'vehicle_count')}):** "
        f"t = {ttest_result.get('t_statistic', 'N/A')}, p = {ttest_result.get('p_value', 'N/A')}, "
        f"Significant (p < 0.05) = {ttest_result.get('significant_at_0_05', 'N/A')}",
        f"- **Cross-City ANOVA ({anova_result.get('metric', 'aqi')}):** "
        f"F = {anova_result.get('f_statistic', 'N/A')}, p = {anova_result.get('p_value', 'N/A')}, "
        f"Significant (p < 0.05) = {anova_result.get('significant_at_0_05', 'N/A')}",
        "",
        "## 5. Scope Note",
        "Initial release uses descriptive statistics, correlation analysis, hypothesis tests, and visualization—without Machine Learning models.",
    ])

    return "\n".join(lines)


def save_markdown_report(content: str, filename: str = "urbanpulse_report.md", output_dir: Path = REPORTS_DIR) -> Path:
    """Write Markdown report content to `reports/` and return the saved path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / filename
    report_path.write_text(content, encoding="utf-8")
    return report_path
