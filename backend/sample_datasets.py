"""
Reference Indian Geographical Locations & Sample Demo Datasets for CLIMATO.AI.

Provides:
- Verified geographic city/region coordinates across India for Leaflet mapping & search.
- Transparently labelled sample CSV datasets (Flood & Landslide) for ML demonstration
  when external custom datasets have not yet been uploaded by an administrator.
"""

import json
import numpy as np
import pandas as pd

from backend.config import Config
from backend.db import get_connection, utc_now_iso

# Standard geographic coordinates for major Indian cities & hazard-prone regions
INDIA_LOCATIONS = [
    {"name": "Chennai, Tamil Nadu", "city": "Chennai", "state": "Tamil Nadu", "lat": 13.0827, "lon": 80.2707, "elevation_m": 6.0, "slope_deg": 1.2, "soil_type": "Alluvial Clay", "zone": "Coastal Flood Basin"},
    {"name": "Coimbatore, Tamil Nadu", "city": "Coimbatore", "state": "Tamil Nadu", "lat": 11.0168, "lon": 76.9558, "elevation_m": 411.0, "slope_deg": 7.5, "soil_type": "Red Loam", "zone": "Western Ghats Foothills"},
    {"name": "Ooty (Nilgiris), Tamil Nadu", "city": "Ooty", "state": "Tamil Nadu", "lat": 11.4102, "lon": 76.6950, "elevation_m": 2240.0, "slope_deg": 28.4, "soil_type": "Lateritic Hill Soil", "zone": "High-Slope Mountain Zone"},
    {"name": "Cuddalore, Tamil Nadu", "city": "Cuddalore", "state": "Tamil Nadu", "lat": 11.7480, "lon": 79.7714, "elevation_m": 4.0, "slope_deg": 0.9, "soil_type": "Coastal Sandy Loam", "zone": "Deltaic Floodplain"},
    {"name": "Thanjavur, Tamil Nadu", "city": "Thanjavur", "state": "Tamil Nadu", "lat": 10.7870, "lon": 79.1378, "elevation_m": 59.0, "slope_deg": 1.4, "soil_type": "Cauvery Alluvial Clay", "zone": "River Delta Zone"},
    {"name": "Madurai, Tamil Nadu", "city": "Madurai", "state": "Tamil Nadu", "lat": 9.9252, "lon": 78.1198, "elevation_m": 134.0, "slope_deg": 2.3, "soil_type": "Black Cotton Soil", "zone": "Vaigai River Basin"},
    {"name": "Tiruchirappalli, Tamil Nadu", "city": "Tiruchirappalli", "state": "Tamil Nadu", "lat": 10.7905, "lon": 78.7047, "elevation_m": 88.0, "slope_deg": 1.9, "soil_type": "Alluvial Loam", "zone": "Central River Corridor"},
    {"name": "Kodaikanal, Tamil Nadu", "city": "Kodaikanal", "state": "Tamil Nadu", "lat": 10.2381, "lon": 77.4892, "elevation_m": 2133.0, "slope_deg": 26.0, "soil_type": "Hill Forest Loam", "zone": "Palani Hills Slope"},
    {"name": "Vellore, Tamil Nadu", "city": "Vellore", "state": "Tamil Nadu", "lat": 12.9165, "lon": 79.1325, "elevation_m": 216.0, "slope_deg": 5.2, "soil_type": "Red Sandy Loam", "zone": "Palar Basin"},
    {"name": "Tirunelveli, Tamil Nadu", "city": "Tirunelveli", "state": "Tamil Nadu", "lat": 8.7139, "lon": 77.7567, "elevation_m": 47.0, "slope_deg": 3.1, "soil_type": "Red & Black Mixed", "zone": "Thamirabarani Basin"},
    {"name": "Wayanad, Kerala", "city": "Wayanad", "state": "Kerala", "lat": 11.6854, "lon": 76.1320, "elevation_m": 920.0, "slope_deg": 29.8, "soil_type": "Lateritic Clay", "zone": "Western Ghats Landslide Belt"},
    {"name": "Idukki, Kerala", "city": "Idukki", "state": "Kerala", "lat": 9.9189, "lon": 77.1025, "elevation_m": 1200.0, "slope_deg": 31.5, "soil_type": "Lateritic Hill Soil", "zone": "Highland Steep Terrain"},
    {"name": "Kochi, Kerala", "city": "Kochi", "state": "Kerala", "lat": 9.9312, "lon": 76.2673, "elevation_m": 3.0, "slope_deg": 0.8, "soil_type": "Coastal Alluvial", "zone": "Backwater Flood Zone"},
    {"name": "Mumbai, Maharashtra", "city": "Mumbai", "state": "Maharashtra", "lat": 19.0760, "lon": 72.8777, "elevation_m": 14.0, "slope_deg": 2.0, "soil_type": "Coastal Clay", "zone": "Konkan Coastal Monsoon Belt"},
    {"name": "Pune, Maharashtra", "city": "Pune", "state": "Maharashtra", "lat": 18.5204, "lon": 73.8567, "elevation_m": 560.0, "slope_deg": 6.4, "soil_type": "Basaltic Black Soil", "zone": "Sahyadri Leeward Basin"},
    {"name": "Bengaluru, Karnataka", "city": "Bengaluru", "state": "Karnataka", "lat": 12.9716, "lon": 77.5946, "elevation_m": 920.0, "slope_deg": 3.2, "soil_type": "Red Loam", "zone": "Deccan Plateau"},
    {"name": "Kodagu (Coorg), Karnataka", "city": "Kodagu", "state": "Karnataka", "lat": 12.4244, "lon": 75.7382, "elevation_m": 1150.0, "slope_deg": 24.5, "soil_type": "Lateritic Loam", "zone": "Western Ghats Slope"},
    {"name": "Joshimath, Uttarakhand", "city": "Joshimath", "state": "Uttarakhand", "lat": 30.5506, "lon": 79.5660, "elevation_m": 1875.0, "slope_deg": 34.0, "soil_type": "Glacial Moraine / Schist", "zone": "Himalayan Seismic Slope"},
    {"name": "Dehradun, Uttarakhand", "city": "Dehradun", "state": "Uttarakhand", "lat": 30.3165, "lon": 78.0322, "elevation_m": 640.0, "slope_deg": 12.2, "soil_type": "Piedmont Alluvial", "zone": "Shivalik Foothills"},
    {"name": "Shimla, Himachal Pradesh", "city": "Shimla", "state": "Himachal Pradesh", "lat": 31.1048, "lon": 77.1734, "elevation_m": 2276.0, "slope_deg": 30.2, "soil_type": "Mountain Podzol", "zone": "Lesser Himalayas"},
    {"name": "Srinagar, Jammu & Kashmir", "city": "Srinagar", "state": "Jammu & Kashmir", "lat": 34.0837, "lon": 74.7973, "elevation_m": 1585.0, "slope_deg": 8.5, "soil_type": "Lacustrine Silt", "zone": "Jhelum Floodplain"},
    {"name": "Guwahati, Assam", "city": "Guwahati", "state": "Assam", "lat": 26.1445, "lon": 91.7362, "elevation_m": 55.0, "slope_deg": 3.4, "soil_type": "Brahmaputra Alluvial", "zone": "Brahmaputra Flood Corridor"},
    {"name": "Darjeeling, West Bengal", "city": "Darjeeling", "state": "West Bengal", "lat": 27.0410, "lon": 88.2663, "elevation_m": 2042.0, "slope_deg": 32.1, "soil_type": "Sandy Micaceous Loam", "zone": "Eastern Himalayan Slope"},
    {"name": "Kolkata, West Bengal", "city": "Kolkata", "state": "West Bengal", "lat": 22.5726, "lon": 88.3639, "elevation_m": 9.0, "slope_deg": 0.7, "soil_type": "Gangetic Alluvial Silt", "zone": "Lower Deltaic Plain"},
    {"name": "Bhubaneswar, Odisha", "city": "Bhubaneswar", "state": "Odisha", "lat": 20.2961, "lon": 85.8245, "elevation_m": 45.0, "slope_deg": 1.8, "soil_type": "Lateritic & Alluvial", "zone": "Cyclonic Coastal Plain"},
    {"name": "Patna, Bihar", "city": "Patna", "state": "Bihar", "lat": 25.5941, "lon": 85.1376, "elevation_m": 53.0, "slope_deg": 0.6, "soil_type": "Gangetic Silt", "zone": "Ganga River Floodplain"},
    {"name": "New Delhi, Delhi", "city": "New Delhi", "state": "Delhi", "lat": 28.6139, "lon": 77.2090, "elevation_m": 216.0, "slope_deg": 1.1, "soil_type": "Yamuna Alluvial", "zone": "Yamuna Basin"},
    {"name": "Hyderabad, Telangana", "city": "Hyderabad", "state": "Telangana", "lat": 17.3850, "lon": 78.4867, "elevation_m": 542.0, "slope_deg": 2.9, "soil_type": "Red Sandy Clay", "zone": "Musi Urban Catchment"},
    {"name": "Ahmedabad, Gujarat", "city": "Ahmedabad", "state": "Gujarat", "lat": 23.0225, "lon": 72.5714, "elevation_m": 53.0, "slope_deg": 1.0, "soil_type": "Sandy Alluvial", "zone": "Sabarmati Basin"},
    {"name": "Gangtok, Sikkim", "city": "Gangtok", "state": "Sikkim", "lat": 27.3314, "lon": 88.6138, "elevation_m": 1650.0, "slope_deg": 33.4, "soil_type": "Steep Mountain Loam", "zone": "Teesta Highland Slope"},
]


def find_location(query: str) -> dict:
    """Match a location string against the curated India locations catalog."""
    q = (query or "").strip().lower()
    if not q:
        return INDIA_LOCATIONS[0]
    for loc in INDIA_LOCATIONS:
        if q == loc["name"].lower() or q == loc["city"].lower():
            return loc
    for loc in INDIA_LOCATIONS:
        if q in loc["name"].lower() or q in loc["state"].lower() or q in loc["zone"].lower():
            return loc
    return INDIA_LOCATIONS[0]


def generate_demo_flood_dataset(output_path) -> pd.DataFrame:
    """
    Build a labelled demonstration flood classification dataset combining real IMD
    subdivision climatology statistics (when present) with hydrological indicators.
    """
    rng = np.random.default_rng(42)
    rows = []

    imd_path = Config.RAW_DATA_DIR / "Sub_Division_IMD_2017.xlsx"
    if imd_path.exists():
        try:
            imd = pd.read_excel(imd_path).dropna(subset=["SUBDIVISION", "YEAR", "ANNUAL"])
            sample_imd = imd.tail(600).reset_index(drop=True)
            for _, r in sample_imd.iterrows():
                monsoon_rain = float(r.get("JJAS", 450.0) or 450.0)
                ond_rain = float(r.get("OND", 180.0) or 180.0)
                peak_month = float(max(r.get("JUL", 100.0) or 0.0, r.get("AUG", 100.0) or 0.0, r.get("NOV", 100.0) or 0.0))
                rainfall_mm = round(float(np.clip(peak_month * 0.85 + rng.normal(0, 22), 5.0, 520.0)), 2)
                temperature_c = round(float(np.clip(31.5 - (rainfall_mm / 45.0) + rng.normal(0, 1.8), 18.0, 41.0)), 2)
                humidity_pct = round(float(np.clip(52.0 + (rainfall_mm / 8.5) + rng.normal(0, 5.5), 30.0, 98.0)), 2)
                water_level_m = round(float(np.clip(1.6 + (rainfall_mm / 62.0) + (ond_rain / 550.0) + rng.normal(0, 0.45), 0.5, 11.5)), 2)
                soil_moisture = round(float(np.clip(0.24 + (rainfall_mm / 500.0) + rng.normal(0, 0.06), 0.10, 0.96)), 3)
                historical_floods = int(np.clip((monsoon_rain + ond_rain) / 420.0 + rng.integers(0, 2), 0, 6))

                hazard_index = (
                    0.42 * (rainfall_mm / 260.0)
                    + 0.28 * (water_level_m / 6.5)
                    + 0.18 * (humidity_pct / 95.0)
                    + 0.12 * soil_moisture
                )
                flood_occurred = int(hazard_index >= 0.72)
                rows.append({
                    "subdivision": str(r["SUBDIVISION"]),
                    "year": int(r["YEAR"]),
                    "rainfall_mm": rainfall_mm,
                    "temperature_c": temperature_c,
                    "humidity_percent": humidity_pct,
                    "river_water_level_m": water_level_m,
                    "soil_moisture": soil_moisture,
                    "historical_flood_events": historical_floods,
                    "flood_occurred": flood_occurred,
                })
        except Exception:
            rows = []

    if not rows:
        for idx in range(600):
            rainfall_mm = round(float(rng.gamma(2.2, 68.0)), 2)
            temperature_c = round(float(np.clip(32.0 - rainfall_mm / 50.0 + rng.normal(0, 2.0), 18.0, 40.0)), 2)
            humidity_pct = round(float(np.clip(50.0 + rainfall_mm / 7.5 + rng.normal(0, 6.0), 28.0, 99.0)), 2)
            water_level_m = round(float(np.clip(1.4 + rainfall_mm / 58.0 + rng.normal(0, 0.5), 0.4, 11.0)), 2)
            soil_moisture = round(float(np.clip(0.22 + rainfall_mm / 460.0 + rng.normal(0, 0.06), 0.10, 0.96)), 3)
            historical_floods = int(rng.integers(0, 5))
            hazard_index = 0.42 * (rainfall_mm / 240.0) + 0.30 * (water_level_m / 6.0) + 0.16 * (humidity_pct / 95.0) + 0.12 * soil_moisture
            rows.append({
                "subdivision": INDIA_LOCATIONS[idx % len(INDIA_LOCATIONS)]["state"],
                "year": 2018 + (idx % 7),
                "rainfall_mm": rainfall_mm,
                "temperature_c": temperature_c,
                "humidity_percent": humidity_pct,
                "river_water_level_m": water_level_m,
                "soil_moisture": soil_moisture,
                "historical_flood_events": historical_floods,
                "flood_occurred": int(hazard_index >= 0.70),
            })

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def generate_demo_landslide_dataset(output_path) -> pd.DataFrame:
    """Build a clearly labelled demonstration landslide classification CSV dataset."""
    rng = np.random.default_rng(108)
    soil_types = ["Lateritic Clay", "Glacial Moraine", "Hill Forest Loam", "Sandy Micaceous Loam", "Alluvial Silt"]
    geo_classes = ["Fractured Schist", "Weathered Basalt", "Sedimentary Shale", "Granitic Gneiss"]
    rows = []

    for idx in range(600):
        rainfall_intensity = round(float(np.clip(rng.gamma(2.0, 52.0), 5.0, 380.0)), 2)
        soil_moisture = round(float(np.clip(0.22 + rainfall_intensity / 450.0 + rng.normal(0, 0.08), 0.10, 0.96)), 3)
        slope_angle = round(float(np.clip(rng.uniform(3.0, 42.0), 2.0, 45.0)), 2)
        elevation_m = round(float(np.clip(rng.uniform(40.0, 2600.0), 10.0, 3200.0)), 1)
        soil_type = soil_types[idx % len(soil_types)]
        geo_cond = geo_classes[idx % len(geo_classes)]

        soil_factor = 0.15 if soil_type in ("Lateritic Clay", "Glacial Moraine") else 0.05
        stability_stress = (
            0.36 * (rainfall_intensity / 200.0)
            + 0.30 * (slope_angle / 36.0)
            + 0.22 * soil_moisture
            + 0.12 * (elevation_m / 2400.0)
            + soil_factor
        )
        landslide_occurred = int(stability_stress >= 0.78)
        rows.append({
            "region": INDIA_LOCATIONS[idx % len(INDIA_LOCATIONS)]["name"],
            "rainfall_intensity_mm": rainfall_intensity,
            "soil_moisture": soil_moisture,
            "slope_angle_deg": slope_angle,
            "elevation_m": elevation_m,
            "soil_type": soil_type,
            "geological_condition": geo_cond,
            "landslide_occurred": landslide_occurred,
        })

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def ensure_sample_datasets_and_seed_alerts() -> None:
    """Create sample demo datasets on disk and seed initial demo alerts if alerts table is empty."""
    Config.ensure_directories()
    flood_sample = Config.SAMPLE_DATA_DIR / "demo_flood_india.csv"
    landslide_sample = Config.SAMPLE_DATA_DIR / "demo_landslide_india.csv"

    if not flood_sample.exists():
        generate_demo_flood_dataset(flood_sample)
    if not landslide_sample.exists():
        generate_demo_landslide_dataset(landslide_sample)

    conn = get_connection()
    try:
        alert_count = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        if alert_count == 0:
            now = utc_now_iso()
            demo_alerts = [
                ("Chennai, Tamil Nadu", "Flood", "Moderate", "Yellow", "Simulated Baseline: Monitor coastal drainage channels and stormwater outfalls prior to monsoon peaks.", 1, 0, "system", now),
                ("Wayanad, Kerala", "Landslide", "High", "Orange", "Simulated Baseline: Inspect steep lateritic slopes and restrict heavy excavation during intense rainfall.", 1, 0, "system", now),
                ("Ooty (Nilgiris), Tamil Nadu", "Landslide", "Moderate", "Yellow", "Simulated Baseline: Track soil saturation across ghat roads and clear culvert blockages.", 1, 0, "system", now),
                ("Bengaluru, Karnataka", "General Weather", "Safe", "Green", "Simulated Baseline: Conditions within normal seasonal thresholds; routine monitoring active.", 1, 0, "system", now),
            ]
            conn.executemany(
                """
                INSERT INTO alerts (location_name, disaster_type, risk_level, alert_color, recommended_action, is_demo, acknowledged, created_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                demo_alerts,
            )
            conn.commit()
    finally:
        conn.close()
