import json
import os
import tempfile
import time
import traceback
from datetime import datetime, timedelta, timezone

import ee
import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

MYT = timezone(timedelta(hours=8))
PROJECT_ID = "winged-bliss-286201"
ASSET_PREFIX = f"projects/{PROJECT_ID}/assets/"
KEY_PATH = "gee-key.json"
META_PATH = "models/model_meta.json"
FORECAST_PATH = "models/latest_forecast.json"

THESIS_KPIS = {
    "svm_oa": 94.93,
    "svm_kappa": 0.8985,
    "flooded_area_km2": 114.42,
    "erosion_ha": 99.24,
    "accretion_ha": 121.29,
    "net_change_ha": 22.05,
    "class1_flood_ha": 930.44,
    "class2_erosion_ha": 1792.91,
    "class3_dual_ha": 726.27,
    "class3_dual_pct": 21.05,
}

app = FastAPI(title="Kuantan-Pekan Coastal Monitoring & Flood Dashboard")
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

model_meta = {}
gee_initialized = False
gee_cache = {"expires": 0, "data": None}
telemetry_cache = {"expires": 0, "data": None}


def init_services():
    global model_meta, gee_initialized

    if os.path.exists(META_PATH):
        with open(META_PATH, "r") as f:
            model_meta = json.load(f)

    gee_key_env = os.environ.get("GEE_KEY_JSON")
    key_file = KEY_PATH
    if gee_key_env:
        key_file = os.path.join(tempfile.gettempdir(), "gee-key.json")
        with open(key_file, "w") as f:
            f.write(gee_key_env)

    if os.path.exists(key_file):
        try:
            with open(key_file, "r") as f:
                sa_info = json.load(f)
            creds = ee.ServiceAccountCredentials(sa_info["client_email"], key_file)
            ee.Initialize(credentials=creds, project=PROJECT_ID)
            gee_initialized = True
            print(f"GEE authenticated as {sa_info['client_email']}.")
        except Exception as e:
            print("GEE initialization failed:", e)


init_services()


@app.get("/")
def serve_index():
    return FileResponse("static/index.html")


@app.get("/api/summary")
def get_summary():
    return {
        "kpis": THESIS_KPIS,
        "model_meta": model_meta,
        "gee_ready": gee_initialized,
        "server_time_myt": datetime.now(MYT).strftime("%Y-%m-%d %H:%M MYT"),
    }


def _latest_pass_myt(collection_id: str, aoi) -> str:
    try:
        now_utc = datetime.now(timezone.utc)
        start_str = (now_utc - timedelta(days=45)).strftime("%Y-%m-%d")
        end_str = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
        col = (
            ee.ImageCollection(collection_id)
            .filterBounds(aoi)
            .filterDate(start_str, end_str)
            .sort("system:time_start", False)
        )
        ts = col.first().get("system:time_start").getInfo()
        if ts:
            dt = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).astimezone(MYT)
            return dt.strftime("%Y-%m-%d %H:%M MYT")
    except Exception:
        pass
    return "Unavailable"


@app.get("/api/gee-layers")
def get_gee_layers():
    if not gee_initialized:
        return {"error": "GEE service account not initialized. Set GEE_KEY_JSON secret."}

    now = time.time()
    if gee_cache["data"] and now < gee_cache["expires"]:
        return gee_cache["data"]

    try:
        aoi = ee.Geometry.Rectangle([103.25, 3.45, 103.48, 3.90])
        layer_specs = [
            (
                "exposure",
                "Integrated Coastal Exposure (1 km)",
                ee.Image(ASSET_PREFIX + "KuantanPekan_Exposure_Classes").select(0).selfMask(),
                {"min": 1, "max": 3, "palette": ["00FFFF", "FFA500", "FF00FF"]},
                True,
            ),
            (
                "svm_flood",
                "SVM Flood Extent (2024 Monsoon)",
                ee.Image(ASSET_PREFIX + "KuantanPekan_SVM_Flood").select(0).eq(1).selfMask(),
                {"palette": ["2563EB"]},
                True,
            ),
            (
                "shoreline_2019",
                "Shoreline 2019 (Baseline)",
                ee.Image(ASSET_PREFIX + "KuantanPekan_Shoreline_2019").select(0).gt(0).selfMask(),
                {"palette": ["FACC15"]},
                False,
            ),
            (
                "shoreline_2025",
                "Shoreline 2025 (Recent)",
                ee.Image(ASSET_PREFIX + "KuantanPekan_Shoreline_2025").select(0).gt(0).selfMask(),
                {"palette": ["EF4444"]},
                False,
            ),
            (
                "erosion",
                "Coastal Erosion (2019–2025)",
                ee.Image(ASSET_PREFIX + "KuantanPekan_Erosion_2019_2025").select(0).gt(0).selfMask(),
                {"palette": ["FF2E2E"]},
                False,
            ),
            (
                "accretion",
                "Coastal Accretion (2019–2025)",
                ee.Image(ASSET_PREFIX + "KuantanPekan_Accretion_2019_2025").select(0).gt(0).selfMask(),
                {"palette": ["22C55E"]},
                False,
            ),
        ]

        layers = [
            {
                "key": key,
                "label": label,
                "url": img.getMapId(vis)["tile_fetcher"].url_format,
                "default_on": default_on,
            }
            for key, label, img, vis, default_on in layer_specs
        ]

        payload = {
            "layers": layers,
            "satellite_passes": {
                "sentinel1_sar": _latest_pass_myt("COPERNICUS/S1_GRD", aoi),
                "sentinel2_optical": _latest_pass_myt("COPERNICUS/S2_SR_HARMONIZED", aoi),
            },
            "cached_at_myt": datetime.now(MYT).strftime("%Y-%m-%d %H:%M MYT"),
        }
        gee_cache["data"] = payload
        gee_cache["expires"] = now + 3600
        return payload
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


def _classify_risk(peak_q: float, thresholds: dict) -> dict:
    p75 = thresholds.get("alert_p75", 1327.9)
    p90 = thresholds.get("warning_p90", 1959.7)
    p95 = thresholds.get("danger_p95", 2648.1)
    if peak_q >= p95:
        return {"level": "DANGER", "color": "#ef4444", "detail": f"Exceeds P95 threshold ({p95} m³/s)"}
    if peak_q >= p90:
        return {"level": "WARNING", "color": "#f97316", "detail": f"Exceeds P90 threshold ({p90} m³/s)"}
    if peak_q >= p75:
        return {"level": "ALERT", "color": "#eab308", "detail": f"Exceeds P75 threshold ({p75} m³/s)"}
    return {"level": "NORMAL", "color": "#22c55e", "detail": f"Below P75 alert ({p75} m³/s)"}


@app.get("/api/telemetry-forecast")
def get_telemetry_and_forecast():
    now = time.time()
    if telemetry_cache["data"] and now < telemetry_cache["expires"]:
        return telemetry_cache["data"]

    river_lat = model_meta.get("river_lat", 3.525)
    river_lon = model_meta.get("river_lon", 103.325)
    weather_lat = model_meta.get("weather_lat", 3.53)
    weather_lon = model_meta.get("weather_lon", 103.42)
    marine_lat, marine_lon = 3.53, 103.50

    try:
        # 1. Live hourly weather
        w_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": weather_lat,
                "longitude": weather_lon,
                "hourly": "precipitation",
                "current": "temperature_2m,precipitation,wind_speed_10m,wind_gusts_10m",
                "forecast_days": 3,
                "timezone": "Asia/Kuala_Lumpur",
            },
            timeout=30,
        )
        w_resp.raise_for_status()
        w_json = w_resp.json()

        # 2. Live coastal wave & sea level
        m_resp = requests.get(
            "https://marine-api.open-meteo.com/v1/marine",
            params={
                "latitude": marine_lat,
                "longitude": marine_lon,
                "hourly": "wave_height,sea_level_height_msl",
                "forecast_days": 3,
                "timezone": "Asia/Kuala_Lumpur",
            },
            timeout=30,
        )
        m_hourly = m_resp.json().get("hourly", {}) if m_resp.ok else {}
        marine_map = {}
        for t, wh, sl in zip(
            m_hourly.get("time", []),
            m_hourly.get("wave_height", []),
            m_hourly.get("sea_level_height_msl", []),
        ):
            marine_map[t] = (wh, sl)

        # 3. Live Sungai Pahang recent 14d river discharge
        f_resp = requests.get(
            "https://flood-api.open-meteo.com/v1/flood",
            params={
                "latitude": river_lat,
                "longitude": river_lon,
                "daily": "river_discharge",
                "past_days": 14,
                "forecast_days": 1,
                "timezone": "GMT",
            },
            timeout=30,
        )
        f_resp.raise_for_status()
        f_daily = f_resp.json()["daily"]
        today_str = datetime.now(MYT).strftime("%Y-%m-%d")
        recent_discharge = [
            {"date": d, "y": round(float(q), 1)}
            for d, q in zip(f_daily["time"], f_daily["river_discharge"])
            if d <= today_str and q is not None
        ][-14:]

        # 4. Load daily NeuralProphet 7-day forecast generated by update_forecast.py
        np_forecast = []
        np_error = None
        if os.path.exists(FORECAST_PATH):
            with open(FORECAST_PATH, "r") as f:
                fc_data = json.load(f)
            np_forecast = fc_data.get("forecast_7d", [])
        else:
            np_error = "Forecast file missing. Run update_forecast.py."

        # 5. Build 48-hour coastal window
        now_hour = datetime.now(MYT).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        end_hour = now_hour + timedelta(hours=48)
        labels, precip_48, wave_48, sea_48 = [], [], [], []
        for t_str, p_val in zip(w_json["hourly"]["time"], w_json["hourly"]["precipitation"]):
            dt = datetime.fromisoformat(t_str)
            if now_hour <= dt < end_hour:
                wh, sl = marine_map.get(t_str, (None, None))
                labels.append(dt.strftime("%d %b %H:%M"))
                precip_48.append(round(float(p_val or 0.0), 2))
                wave_48.append(round(float(wh), 2) if wh is not None else None)
                sea_48.append(round(float(sl), 2) if sl is not None else None)

        current_w = w_json.get("current", {})
        cur_wave = next((x for x in wave_48 if x is not None), None)
        cur_sea = next((x for x in sea_48 if x is not None), None)
        cur_q = recent_discharge[-1]["y"] if recent_discharge else 0.0

        peak_7d = max([cur_q] + [p["yhat"] for p in np_forecast])
        risk = _classify_risk(peak_7d, model_meta.get("thresholds_m3s", {}))

        payload = {
            "updated_at_myt": datetime.now(MYT).strftime("%Y-%m-%d %H:%M MYT"),
            "risk": risk,
            "peak_7d_m3s": round(peak_7d, 1),
            "current": {
                "temp_c": current_w.get("temperature_2m"),
                "precip_mm": current_w.get("precipitation"),
                "wind_kmh": current_w.get("wind_speed_10m"),
                "gusts_kmh": current_w.get("wind_gusts_10m"),
                "wave_m": cur_wave,
                "sea_level_m": cur_sea,
                "discharge_m3s": cur_q,
            },
            "recent_discharge": recent_discharge,
            "forecast_7d": np_forecast,
            "np_error": np_error,
            "thresholds": model_meta.get("thresholds_m3s", {}),
            "hourly_48h": {
                "labels": labels,
                "precip_mm": precip_48,
                "wave_m": wave_48,
                "sea_level_m": sea_48,
            },
        }
        telemetry_cache["data"] = payload
        telemetry_cache["expires"] = now + 900
        return payload
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}