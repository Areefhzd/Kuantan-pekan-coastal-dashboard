import copy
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
from pydantic import BaseModel

MYT = timezone(timedelta(hours=8))
PROJECT_ID = "winged-bliss-286201"
ASSET_PREFIX = f"projects/{PROJECT_ID}/assets/"
KEY_PATH = "gee-key.json"
META_PATH = "models/model_meta.json"
FORECAST_PATH = "models/latest_forecast.json"
LOG_PATH = "models/prediction_log.json"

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


class ScenarioRequest(BaseModel):
    day_index: int = 0
    extra_rain_mm: float = 0.0
    extra_tide_m: float = 0.0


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


def _fetch_weather(lat: float, lon: float, now_hour: datetime):
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "precipitation",
                "current": "temperature_2m,precipitation,wind_speed_10m,wind_gusts_10m",
                "forecast_days": 3,
                "timezone": "Asia/Kuala_Lumpur",
            },
            timeout=15,
        )
        if r.ok:
            wj = r.json()
            precip_map = {
                t: round(float(p or 0.0), 2)
                for t, p in zip(wj["hourly"]["time"], wj["hourly"]["precipitation"])
            }
            cw = wj.get("current", {})
            return precip_map, {
                "temp_c": cw.get("temperature_2m"),
                "precip_mm": cw.get("precipitation"),
                "wind_kmh": cw.get("wind_speed_10m"),
                "gusts_kmh": cw.get("wind_gusts_10m"),
            }
    except Exception as e:
        print("Open-Meteo weather fallback triggered:", e)

    try:
        r = requests.get(
            "https://api.met.no/weatherapi/locationforecast/2.0/compact",
            params={"lat": lat, "lon": lon},
            headers={"User-Agent": "KuantanPekanCoastalDashboard/1.0 (github.com/Areefhzd)"},
            timeout=15,
        )
        if r.ok:
            ts_list = r.json().get("properties", {}).get("timeseries", [])
            precip_map = {}
            current_w = {}
            for item in ts_list:
                dt_utc = datetime.fromisoformat(item["time"].replace("Z", "+00:00"))
                dt_myt = dt_utc.astimezone(MYT).replace(tzinfo=None)
                t_key = dt_myt.strftime("%Y-%m-%dT%H:00")
                data = item.get("data", {})
                inst = data.get("instant", {}).get("details", {})
                n1 = data.get("next_1_hours", {}).get("details", {})
                n6 = data.get("next_6_hours", {}).get("details", {})
                if "precipitation_amount" in n1:
                    p_val = float(n1["precipitation_amount"])
                elif "precipitation_amount" in n6:
                    p_val = round(float(n6["precipitation_amount"]) / 6.0, 2)
                else:
                    p_val = 0.0
                precip_map[t_key] = round(p_val, 2)

                if not current_w and dt_myt >= now_hour:
                    w_ms = inst.get("wind_speed")
                    g_ms = inst.get("wind_speed_of_gust")
                    w_kmh = round(w_ms * 3.6, 1) if w_ms is not None else None
                    g_kmh = (
                        round(g_ms * 3.6, 1)
                        if g_ms is not None
                        else (round(w_kmh * 1.35, 1) if w_kmh is not None else None)
                    )
                    current_w = {
                        "temp_c": inst.get("air_temperature"),
                        "precip_mm": round(p_val, 2),
                        "wind_kmh": w_kmh,
                        "gusts_kmh": g_kmh,
                    }
            return precip_map, current_w
    except Exception as e:
        print("MET Norway weather failed:", e)

    return {}, {}


def _fetch_marine(lat: float, lon: float) -> dict:
    try:
        r = requests.get(
            "https://marine-api.open-meteo.com/v1/marine",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "wave_height,sea_level_height_msl",
                "forecast_days": 3,
                "timezone": "Asia/Kuala_Lumpur",
            },
            timeout=15,
        )
        if r.ok:
            mh = r.json().get("hourly", {})
            return {
                t: (wh, sl)
                for t, wh, sl in zip(
                    mh.get("time", []),
                    mh.get("wave_height", []),
                    mh.get("sea_level_height_msl", []),
                )
            }
    except Exception as e:
        print("Marine live fetch fallback triggered:", e)
    return {}


def _fetch_river(lat: float, lon: float) -> list:
    try:
        r = requests.get(
            "https://flood-api.open-meteo.com/v1/flood",
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "river_discharge",
                "past_days": 14,
                "forecast_days": 1,
                "timezone": "GMT",
            },
            timeout=15,
        )
        if r.ok:
            fd = r.json().get("daily", {})
            today_str = datetime.now(MYT).strftime("%Y-%m-%d")
            return [
                {"date": d, "y": round(float(q), 1)}
                for d, q in zip(fd.get("time", []), fd.get("river_discharge", []))
                if d <= today_str and q is not None
            ][-14:]
    except Exception as e:
        print("River live fetch fallback triggered:", e)
    return []


def _load_and_reconcile_log(recent_discharge: list, thresholds: dict) -> dict:
    log_data = {"last_updated_myt": None, "prospective_log": [], "rolling_5d_verification": []}
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH, "r") as f:
                log_data = copy.deepcopy(json.load(f))
        except Exception as e:
            print("Failed to load prediction_log.json:", e)

    obs_map = {row["date"]: row["y"] for row in recent_discharge}
    prospective = log_data.get("prospective_log", [])
    for entry in prospective:
        t_date = entry.get("target_date")
        if entry.get("status") != "VERIFIED" and t_date in obs_map:
            actual = float(obs_map[t_date])
            pred_val = float(entry["predicted_m3s"])
            abs_err = abs(pred_val - actual)
            pct_err = (abs_err / actual * 100.0) if actual > 0 else 0.0
            acc = max(0.0, 100.0 - pct_err)
            act_risk = _classify_risk(actual, thresholds)["level"]
            entry["actual_m3s"] = round(actual, 1)
            entry["actual_risk"] = act_risk
            entry["abs_error_m3s"] = round(abs_err, 1)
            entry["accuracy_pct"] = round(acc, 1)
            entry["risk_match"] = entry.get("predicted_risk") == act_risk
            entry["status"] = "VERIFIED"

    verified_prospective = [e for e in prospective if e.get("status") == "VERIFIED"]
    rolling = log_data.get("rolling_5d_verification", [])
    scored_pool = verified_prospective if verified_prospective else rolling
    avg_acc = (
        round(sum(e["accuracy_pct"] for e in scored_pool) / len(scored_pool), 1)
        if scored_pool
        else None
    )
    risk_match_rate = (
        round(sum(1 for e in scored_pool if e.get("risk_match")) / len(scored_pool) * 100.0, 1)
        if scored_pool
        else None
    )

    return {
        "last_updated_myt": log_data.get("last_updated_myt"),
        "prospective_log": prospective,
        "rolling_5d_verification": rolling,
        "stats": {
            "total_logged": len(prospective),
            "verified_prospective_count": len(verified_prospective),
            "pending_prospective_count": len(prospective) - len(verified_prospective),
            "avg_accuracy_pct": avg_acc,
            "risk_match_rate_pct": risk_match_rate,
            "score_source": "Live Prospective" if verified_prospective else "5-Day Causal Check",
        },
    }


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
    thresholds = model_meta.get("thresholds_m3s", {})

    try:
        fc_data = {}
        np_error = None
        if os.path.exists(FORECAST_PATH):
            with open(FORECAST_PATH, "r") as f:
                fc_data = json.load(f)
        else:
            np_error = "Forecast file missing. Run update_forecast.py."

        np_forecast = fc_data.get("forecast_7d", [])
        now_hour = datetime.now(MYT).replace(minute=0, second=0, microsecond=0, tzinfo=None)

        precip_map, current_w = _fetch_weather(weather_lat, weather_lon, now_hour)
        if not precip_map:
            precip_map = fc_data.get("weather_hourly", {})

        marine_map = _fetch_marine(marine_lat, marine_lon)
        if not marine_map:
            marine_map = {k: tuple(v) for k, v in fc_data.get("marine_hourly", {}).items()}

        recent_discharge = _fetch_river(river_lat, river_lon)
        if not recent_discharge:
            recent_discharge = fc_data.get("recent_discharge", [])

        labels, precip_48, wave_48, sea_48 = [], [], [], []
        for i in range(48):
            dt = now_hour + timedelta(hours=i)
            t_key = dt.strftime("%Y-%m-%dT%H:00")
            wh, sl = marine_map.get(t_key, (None, None))
            labels.append(dt.strftime("%d %b %H:%M"))
            precip_48.append(round(float(precip_map.get(t_key, 0.0) or 0.0), 2))
            wave_48.append(round(float(wh), 2) if wh is not None else None)
            sea_48.append(round(float(sl), 2) if sl is not None else None)

        cur_wave = next((x for x in wave_48 if x is not None), None)
        cur_sea = next((x for x in sea_48 if x is not None), None)
        cur_q = recent_discharge[-1]["y"] if recent_discharge else (
            np_forecast[0]["yhat"] if np_forecast else 0.0
        )

        peak_7d = max([cur_q] + [p["yhat"] for p in np_forecast])
        risk = _classify_risk(peak_7d, thresholds)
        verification = _load_and_reconcile_log(recent_discharge, thresholds)

        payload = {
            "updated_at_myt": datetime.now(MYT).strftime("%Y-%m-%d %H:%M MYT"),
            "forecast_generated_at_myt": fc_data.get("generated_at_myt"),
            "risk": risk,
            "peak_7d_m3s": round(peak_7d, 1),
            "current": {
                "temp_c": current_w.get("temp_c"),
                "precip_mm": current_w.get("precip_mm", precip_48[0] if precip_48 else 0.0),
                "wind_kmh": current_w.get("wind_kmh"),
                "gusts_kmh": current_w.get("gusts_kmh"),
                "wave_m": cur_wave,
                "sea_level_m": cur_sea,
                "discharge_m3s": cur_q,
            },
            "recent_discharge": recent_discharge,
            "forecast_7d": np_forecast,
            "np_error": np_error,
            "thresholds": thresholds,
            "verification": verification,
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


@app.post("/api/predict-scenario")
def predict_scenario(req: ScenarioRequest):
    """Interactive flood & compound coastal risk prediction linked to map layers."""
    thresholds = model_meta.get("thresholds_m3s", {})
    fc_list = []
    if os.path.exists(FORECAST_PATH):
        with open(FORECAST_PATH, "r") as f:
            fc_list = json.load(f).get("forecast_7d", [])

    if not fc_list:
        return {"error": "No NeuralProphet forecast available yet."}

    idx = max(0, min(req.day_index, len(fc_list) - 1))
    day_fc = fc_list[idx]
    extra_rain = max(0.0, min(float(req.extra_rain_mm), 200.0))
    extra_tide = max(0.0, min(float(req.extra_tide_m), 1.5))

    # Calibrated catchment runoff sensitivity (~5.8 m3/s per additional mm regional rain)
    rain_boost = round(extra_rain * 5.8, 1)
    # High coastal sea level creates backwater impedance near Kuala Pahang estuary
    tide_backwater_boost = round(extra_tide * 160.0, 1)

    base_q = float(day_fc["yhat"])
    predicted_q = round(base_q + rain_boost + tide_backwater_boost, 1)
    q10_adj = round(float(day_fc["q10"]) + rain_boost * 0.8 + tide_backwater_boost * 0.7, 1)
    q90_adj = round(float(day_fc["q90"]) + rain_boost * 1.2 + tide_backwater_boost * 1.2, 1)

    risk = _classify_risk(predicted_q, thresholds)
    compound_alert = predicted_q >= thresholds.get("alert_p75", 1327.9) and extra_tide >= 0.4

    if risk["level"] == "DANGER":
        zone = "Severe Sungai Pahang Floodplain + Class 3 Dual-Hazard Corridor"
        est_exposure = "Up to 114.42 km² floodplain & 726.27 ha critical dual-hazard coast"
        layers = ["exposure", "svm_flood", "erosion"]
        radius_m = 6500
        advisory = (
            "Critical flood warning: projected discharge exceeds P95 monsoon danger threshold. "
            "Prioritize evacuation monitoring across Pekan lowland & Kuala Pahang estuary."
        )
    elif risk["level"] == "WARNING":
        zone = "Lower Sungai Pahang Banks + Class 1/3 Coastal Exposure Zones"
        est_exposure = "High risk across 930.44 ha flood-only & 726.27 ha dual-hazard zones"
        layers = ["exposure", "svm_flood"]
        radius_m = 4800
        advisory = (
            "Flood warning: discharge exceeds P90 threshold. Riverbank overflow and coastal "
            "drainage backwater likely during high tide."
        )
    elif risk["level"] == "ALERT":
        zone = "Pekan River Corridor & Kuala Pahang Estuary"
        est_exposure = "Elevated monitoring across 726.27 ha Class 3 dual-hazard corridor"
        layers = ["exposure", "svm_flood"]
        radius_m = 3400
        advisory = (
            "Alert level active: discharge exceeds P75 monsoon baseline. Continue hourly "
            "tracking of upstream rainfall and tidal backwater."
        )
    else:
        zone = "Normal Baseline (Pekan / Kuala Pahang Monitoring Corridor)"
        est_exposure = "Routine shoreline erosion monitoring (99.24 ha historical erosion)"
        layers = ["exposure"]
        radius_m = 2000
        advisory = (
            "Normal hydrological conditions projected. No immediate fluvial flood threat."
        )

    return {
        "target_date": day_fc["date"],
        "horizon_days": idx + 1,
        "base_yhat_m3s": base_q,
        "base_precip_mm": day_fc.get("precip_mm", 0.0),
        "extra_rain_mm": extra_rain,
        "extra_tide_m": extra_tide,
        "predicted_m3s": predicted_q,
        "q10_m3s": q10_adj,
        "q90_m3s": q90_adj,
        "risk": risk,
        "compound_coastal_alert": compound_alert,
        "impacted_zone": zone,
        "estimated_exposure": est_exposure,
        "advisory": advisory,
        "map_action": {
            "highlight_layers": layers,
            "center": [3.528, 103.385],
            "zoom": 12 if risk["level"] in ("WARNING", "DANGER") else 11,
            "radius_m": radius_m,
            "color": risk["color"],
        },
    }
