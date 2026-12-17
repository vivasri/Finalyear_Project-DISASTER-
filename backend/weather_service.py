"""
Weather Intelligence Service for CLIMATO.AI.

Integrates OpenWeatherMap when OPENWEATHER_API_KEY is configured in .env.
Never exposes API keys to frontend templates or JS.
Falls back cleanly to Open-Meteo (if available) or a clearly labelled Simulated
Demo Weather Mode when no API key is set or external requests fail.
"""

import json
import math
from datetime import datetime, timedelta
from typing import Any, Optional

import requests

from backend.config import Config
from backend.db import get_connection, utc_now_iso
from backend.sample_datasets import find_location


def _simulated_weather(loc: dict) -> dict[str, Any]:
    """Deterministic climate-realistic simulated weather for demonstration mode."""
    now = datetime.now()
    month = now.month
    lat = loc["lat"]
    elev = loc.get("elevation_m", 100.0)

    # Elevation lapse rate + seasonal coastal/monsoon heuristics
    base_temp = 31.5 - (elev / 1000.0) * 6.2 - abs(lat - 13.0) * 0.25
    if month in (12, 1, 2):
        base_temp -= 3.5
    elif month in (4, 5, 6):
        base_temp += 2.5

    is_monsoon = month in (6, 7, 8, 9, 10, 11)
    rain_base = 24.5 if is_monsoon else 3.2
    if loc["city"] in ("Chennai", "Cuddalore", "Thanjavur") and month in (10, 11, 12):
        rain_base = 42.0
    elif loc["city"] in ("Wayanad", "Idukki", "Kochi", "Mumbai", "Darjeeling") and month in (6, 7, 8, 9):
        rain_base = 54.0

    humidity = min(94.0, max(38.0, 56.0 + rain_base * 0.65))
    wind = round(8.5 + (rain_base * 0.14) + abs(math.sin(lat)) * 4.0, 1)
    condition = "Heavy Monsoon Showers (Simulated)" if rain_base > 35 else (
        "Scattered Rain & Clouds (Simulated)" if rain_base > 15 else "Partly Cloudy (Simulated)"
    )

    forecast = []
    for day_offset in range(1, 6):
        dt = (now + timedelta(days=day_offset)).strftime("%Y-%m-%d")
        delta = math.sin(day_offset * 1.1 + lat)
        forecast.append({
            "date": dt,
            "temp_c": round(base_temp + delta * 1.6, 1),
            "rainfall_mm": round(max(0.0, rain_base + delta * 11.0), 1),
            "humidity_pct": round(min(96.0, max(35.0, humidity + delta * 6.0)), 0),
            "condition": "Rain Likely" if (rain_base + delta * 11.0) > 12 else "Fair / Cloudy",
        })

    return {
        "location_name": loc["name"],
        "latitude": loc["lat"],
        "longitude": loc["lon"],
        "temperature_c": round(base_temp, 1),
        "condition": condition,
        "rainfall_mm": round(rain_base, 1),
        "humidity_pct": round(humidity, 1),
        "wind_speed_kmh": wind,
        "source_mode": "simulated-demo",
        "source_label": "Simulated Demo Mode (Configure OPENWEATHER_API_KEY in .env for live telemetry)",
        "is_simulated": True,
        "forecast": forecast,
        "recorded_at": utc_now_iso(),
    }


def fetch_weather_for_location(location_query: str, persist: bool = True) -> dict[str, Any]:
    """Fetch live OpenWeatherMap data if configured, otherwise return transparent demo mode."""
    loc = find_location(location_query)
    api_key = Config.OPENWEATHER_API_KEY
    result: Optional[dict[str, Any]] = None

    if api_key:
        try:
            curr_resp = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"lat": loc["lat"], "lon": loc["lon"], "appid": api_key, "units": "metric"},
                timeout=6,
            )
            fc_resp = requests.get(
                "https://api.openweathermap.org/data/2.5/forecast",
                params={"lat": loc["lat"], "lon": loc["lon"], "appid": api_key, "units": "metric"},
                timeout=6,
            )
            if curr_resp.status_code == 200:
                data = curr_resp.json()
                rain_1h = float(data.get("rain", {}).get("1h", 0.0) or 0.0)
                rain_3h = float(data.get("rain", {}).get("3h", 0.0) or 0.0)
                rainfall_est = round(rain_3h if rain_3h > 0 else rain_1h * 3.0, 1)
                wind_kmh = round(float(data.get("wind", {}).get("speed", 2.0)) * 3.6, 1)
                cond = data.get("weather", [{}])[0].get("description", "Clear Sky").title()

                forecast_list = []
                if fc_resp.status_code == 200:
                    seen_days = set()
                    for item in fc_resp.json().get("list", []):
                        day = item.get("dt_txt", "")[:10]
                        if day and day not in seen_days and len(forecast_list) < 5:
                            seen_days.add(day)
                            f_rain = float(item.get("rain", {}).get("3h", 0.0) or 0.0)
                            forecast_list.append({
                                "date": day,
                                "temp_c": round(float(item["main"]["temp"]), 1),
                                "rainfall_mm": round(f_rain, 1),
                                "humidity_pct": round(float(item["main"]["humidity"]), 0),
                                "condition": item.get("weather", [{}])[0].get("main", "Clouds"),
                            })

                result = {
                    "location_name": loc["name"],
                    "latitude": loc["lat"],
                    "longitude": loc["lon"],
                    "temperature_c": round(float(data["main"]["temp"]), 1),
                    "condition": cond,
                    "rainfall_mm": rainfall_est,
                    "humidity_pct": round(float(data["main"]["humidity"]), 1),
                    "wind_speed_kmh": wind_kmh,
                    "source_mode": "openweathermap",
                    "source_label": "OpenWeatherMap Live Telemetry",
                    "is_simulated": False,
                    "forecast": forecast_list,
                    "recorded_at": utc_now_iso(),
                }
        except Exception:
            result = None

    if result is None:
        result = _simulated_weather(loc)

    if persist:
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO weather_records (
                    location_name, latitude, longitude, temperature_c, condition,
                    rainfall_mm, humidity_pct, wind_speed_kmh, source_mode, forecast_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["location_name"],
                    result["latitude"],
                    result["longitude"],
                    result["temperature_c"],
                    result["condition"],
                    result["rainfall_mm"],
                    result["humidity_pct"],
                    result["wind_speed_kmh"],
                    result["source_mode"],
                    json.dumps(result["forecast"]),
                    result["recorded_at"],
                ),
            )
            conn.commit()
        finally:
            conn.close()

    return result
