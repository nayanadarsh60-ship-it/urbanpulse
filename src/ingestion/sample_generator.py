"""Deterministic synthetic sample data generator for UrbanPulse development."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from config.settings import DEFAULT_CITIES, SAMPLE_DATA_DIR

SYNTHETIC_LABEL = "SYNTHETIC_SAMPLE_V1"

CITY_PROFILES: dict[str, dict[str, float]] = {
    "Delhi": {"traffic": 1350, "aqi": 215, "temp": 24.0, "humidity": 55, "pop_m": 32.9, "area": 1484},
    "Mumbai": {"traffic": 1280, "aqi": 140, "temp": 28.5, "humidity": 76, "pop_m": 21.3, "area": 603},
    "Bengaluru": {"traffic": 1150, "aqi": 105, "temp": 22.5, "humidity": 65, "pop_m": 13.6, "area": 741},
    "Chennai": {"traffic": 980, "aqi": 100, "temp": 29.5, "humidity": 74, "pop_m": 11.9, "area": 426},
    "Pune": {"traffic": 890, "aqi": 112, "temp": 24.5, "humidity": 60, "pop_m": 7.2, "area": 516},
    "Kolkata": {"traffic": 1180, "aqi": 175, "temp": 27.0, "humidity": 75, "pop_m": 15.3, "area": 206},
    "Hyderabad": {"traffic": 1090, "aqi": 118, "temp": 26.8, "humidity": 58, "pop_m": 10.8, "area": 650},
    "Ahmedabad": {"traffic": 960, "aqi": 152, "temp": 28.0, "humidity": 50, "pop_m": 8.6, "area": 505},
    "Jaipur": {"traffic": 820, "aqi": 162, "temp": 25.5, "humidity": 46, "pop_m": 4.2, "area": 467},
    "Lucknow": {"traffic": 870, "aqi": 195, "temp": 24.8, "humidity": 57, "pop_m": 3.9, "area": 631},
}

DEFAULT_PROFILE: dict[str, float] = {
    "traffic": 950,
    "aqi": 135,
    "temp": 25.5,
    "humidity": 62,
    "pop_m": 5.5,
    "area": 500,
}

LOCATIONS_BY_CITY: dict[str, list[str]] = {
    "Delhi": ["Connaught Place", "ITO Junction", "Dhaula Kuan"],
    "Mumbai": ["Bandra-Kurla Complex", "Andheri West", "Worli Sea Face"],
    "Bengaluru": ["Silk Board", "Whitefield", "MG Road"],
    "Chennai": ["Anna Salai", "Guindy", "OMR Corridor"],
    "Pune": ["Hinjewadi", "Shivajinagar", "Koregaon Park"],
    "Kolkata": ["Park Street", "Salt Lake Sector V", "Howrah Bridge"],
    "Hyderabad": ["HITEC City", "Gachibowli", "Banjara Hills"],
    "Ahmedabad": ["SG Highway", "Ashram Road", "Navrangpura"],
    "Jaipur": ["MI Road", "Vaishali Nagar", "Malviya Nagar"],
    "Lucknow": ["Hazratganj", "Gomti Nagar", "Charbagh"],
}


def generate_smart_city_samples(
    output_dir: Path = SAMPLE_DATA_DIR,
    cities: list[str] = DEFAULT_CITIES,
    days: int = 30,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate deterministic synthetic CSV files for traffic, air_quality, weather, and population."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-11-08 00:00:00", periods=days * 24, freq="h")

    traffic_rows: list[dict] = []
    air_rows: list[dict] = []
    weather_rows: list[dict] = []
    pop_rows: list[dict] = []

    for city in cities:
        prof = CITY_PROFILES.get(city, DEFAULT_PROFILE)
        locs = LOCATIONS_BY_CITY.get(city, [f"{city} Central", f"{city} North", f"{city} Tech Park"])

        for ts in timestamps:
            hour = ts.hour
            is_weekend = ts.day_of_week >= 5
            rush_factor = 1.45 if hour in (8, 9, 10, 17, 18, 19, 20) else (0.45 if hour < 6 else 1.0)
            weekend_factor = 0.75 if is_weekend else 1.0

            veh = max(50, int(prof["traffic"] * rush_factor * weekend_factor + rng.normal(0, 85)))
            speed = round(float(np.clip(58 - (veh / 45.0) + rng.normal(0, 3.0), 12.0, 75.0)), 1)
            congestion = round(float(np.clip((veh / 1800.0) * 100, 5.0, 99.0)), 1)

            traffic_rows.append({
                "timestamp": ts,
                "city": city,
                "location": locs[hour % len(locs)],
                "vehicle_count": veh,
                "avg_speed_kmh": speed,
                "congestion_index": congestion,
                "is_synthetic": True,
                "data_source": SYNTHETIC_LABEL,
            })

            aqi = max(20.0, round(float(prof["aqi"] * (0.85 + 0.25 * rush_factor) + rng.normal(0, 18)), 1))
            pm25 = round(aqi * 0.58 + float(rng.normal(0, 5)), 1)
            pm10 = round(aqi * 0.92 + float(rng.normal(0, 8)), 1)
            no2 = round(max(5.0, 22.0 + (veh / 45.0) + float(rng.normal(0, 4))), 1)
            so2 = round(max(2.0, 10.0 + float(rng.normal(0, 2.5))), 1)
            co = round(max(0.2, 0.7 + (veh / 1500.0) + float(rng.normal(0, 0.15))), 2)

            air_rows.append({
                "timestamp": ts,
                "city": city,
                "aqi": aqi,
                "pm25": max(5.0, pm25),
                "pm10": max(10.0, pm10),
                "no2": no2,
                "so2": so2,
                "co": co,
                "is_synthetic": True,
                "data_source": SYNTHETIC_LABEL,
            })

            diurnal = -4.0 * np.cos((hour - 14) * np.pi / 12.0)
            temp = round(float(prof["temp"] + diurnal + rng.normal(0, 1.2)), 1)
            hum = round(float(np.clip(prof["humidity"] - diurnal * 1.8 + rng.normal(0, 4.0), 15.0, 98.0)), 1)
            rain = round(float(max(0.0, rng.exponential(1.8))) if rng.random() < 0.12 else 0.0, 1)

            weather_rows.append({
                "timestamp": ts,
                "city": city,
                "temperature_c": temp,
                "humidity_pct": hum,
                "rainfall_mm": rain,
                "is_synthetic": True,
                "data_source": SYNTHETIC_LABEL,
            })

        for idx, year in enumerate(range(2020, 2027)):
            pop = int(prof["pop_m"] * 1_000_000 * ((1.021) ** (idx - 4)))
            density = round(pop / prof["area"], 1)
            urban_pct = round(min(98.0, 68.0 + idx * 1.4 + (prof["pop_m"] / 10.0)), 1)
            pop_rows.append({
                "city": city,
                "year": year,
                "population": pop,
                "area_sq_km": prof["area"],
                "population_density_per_sq_km": density,
                "urbanization_rate_pct": urban_pct,
                "is_synthetic": True,
                "data_source": SYNTHETIC_LABEL,
            })

    datasets = {
        "traffic": pd.DataFrame(traffic_rows),
        "air_quality": pd.DataFrame(air_rows),
        "weather": pd.DataFrame(weather_rows),
        "population": pd.DataFrame(pop_rows),
    }

    saved: dict[str, Path] = {}
    for domain, df in datasets.items():
        # Inject small realistic noise (missing values & duplicates) to exercise cleaning pipeline
        if len(df) > 20:
            missing_idx = rng.choice(df.index, size=max(5, len(df) // 100), replace=False)
            num_cols = [c for c in df.select_dtypes(include="number").columns if c != "year"]
            if num_cols:
                df.loc[missing_idx, num_cols[0]] = np.nan
            dups = df.iloc[:5].copy()
            df = pd.concat([df, dups], ignore_index=True)

        out_path = output_dir / f"synthetic_{domain}_sample.csv"
        df.to_csv(out_path, index=False)
        saved[domain] = out_path

    return saved
