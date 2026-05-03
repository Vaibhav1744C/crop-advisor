"""
Weather & Soil data fetcher using Open-Meteo API (free, no API key required).
Fetches real-time and historical climate data for a given lat/lon.
"""
import requests
import json
import os
from datetime import datetime, timedelta

COORDS_FILE = 'district_coords.json'

# ── Load district coordinates ─────────────────────────────────────────────────
def load_coords():
    if os.path.exists(COORDS_FILE):
        with open(COORDS_FILE) as f:
            return json.load(f)
    return {}

def get_district_coords(district: str, state: str) -> dict | None:
    coords = load_coords()
    key = f"{district}|{state}"
    return coords.get(key)

# ── Open-Meteo: current + 7-day weather ──────────────────────────────────────
def fetch_weather(lat: float, lon: float) -> dict:
    """
    Returns current weather + true 365-day rainfall total and temperature average.
    Uses Open-Meteo archive API for the past year (accurate annual estimate).
    """
    from datetime import date, timedelta

    today     = date.today()
    one_yr_ago = today - timedelta(days=365)

    # ── Current conditions (forecast API) ────────────────────────────────────
    current_data = {}
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "current": ["temperature_2m", "relative_humidity_2m",
                            "precipitation", "wind_speed_10m"],
                "timezone": "Asia/Kolkata",
                "forecast_days": 1,
            },
            timeout=10
        )
        r.raise_for_status()
        current_data = r.json().get("current", {})
    except Exception:
        pass

    # ── Past 365 days (archive API) ───────────────────────────────────────────
    annual_rain = None
    avg_temp    = None
    try:
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": lat, "longitude": lon,
                "start_date": one_yr_ago.isoformat(),
                "end_date":   today.isoformat(),
                "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
                "timezone": "Asia/Kolkata",
            },
            timeout=15
        )
        r.raise_for_status()
        daily = r.json().get("daily", {})

        tmax   = [t for t in daily.get("temperature_2m_max", []) if t is not None]
        tmin   = [t for t in daily.get("temperature_2m_min", []) if t is not None]
        precip = [p for p in daily.get("precipitation_sum",  []) if p is not None]

        if tmax and tmin:
            avg_temp = round((sum(tmax)/len(tmax) + sum(tmin)/len(tmin)) / 2, 1)
        if precip:
            annual_rain = round(sum(precip), 0)
    except Exception:
        pass

    # 30-day rain for display (still useful context)
    total_rain_30d = None
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "daily": ["precipitation_sum"],
                "timezone": "Asia/Kolkata",
                "past_days": 30, "forecast_days": 1,
            },
            timeout=10
        )
        r.raise_for_status()
        p30 = [p for p in r.json().get("daily", {}).get("precipitation_sum", []) if p is not None]
        total_rain_30d = round(sum(p30), 1) if p30 else None
    except Exception:
        pass

    return {
        "current_temp_c":       current_data.get("temperature_2m"),
        "current_humidity_pct": current_data.get("relative_humidity_2m"),
        "current_precip_mm":    current_data.get("precipitation"),
        "wind_speed_kmh":       current_data.get("wind_speed_10m"),
        "avg_temp_30d":         avg_temp,          # actually full-year avg now
        "total_rain_30d_mm":    total_rain_30d,
        "est_annual_rain_mm":   annual_rain,        # true 365-day total
        "source": "Open-Meteo",
    }

# ── Open-Meteo: soil data ─────────────────────────────────────────────────────
def fetch_soil(lat: float, lon: float) -> dict:
    """
    Returns soil temperature and moisture at multiple depths.
    Uses Open-Meteo forecast API soil variables (free, no key).
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": [
            "soil_temperature_0cm",
            "soil_temperature_6cm",
            "soil_moisture_0_to_1cm",
            "soil_moisture_1_to_3cm",
            "soil_moisture_3_to_9cm",
        ],
        "timezone": "Asia/Kolkata",
        "past_days": 1,
        "forecast_days": 1,
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        hourly = data.get("hourly", {})

        def avg(lst):
            vals = [v for v in lst if v is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        return {
            "soil_temp_surface_c":    avg(hourly.get("soil_temperature_0cm", [])),
            "soil_temp_6cm_c":        avg(hourly.get("soil_temperature_6cm", [])),
            "soil_moisture_0_1cm":    avg(hourly.get("soil_moisture_0_to_1cm", [])),
            "soil_moisture_1_3cm":    avg(hourly.get("soil_moisture_1_to_3cm", [])),
            "soil_moisture_3_9cm":    avg(hourly.get("soil_moisture_3_to_9cm", [])),
            "source": "Open-Meteo",
        }
    except Exception as e:
        return {"error": str(e)}

# ── Combined fetch ────────────────────────────────────────────────────────────
def fetch_all(lat: float, lon: float) -> dict:
    weather = fetch_weather(lat, lon)
    soil    = fetch_soil(lat, lon)
    return {"weather": weather, "soil": soil}

# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Nashik, Maharashtra
    result = fetch_all(lat=20.0, lon=73.78)
    print(json.dumps(result, indent=2))
