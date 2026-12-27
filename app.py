import copy
import json
import os
import tempfile
import time
import traceback
from collections import defaultdict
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

# 6 Kuantan-Pekan monitoring zones weighted by GEE 2019-2025 shoreline & exposure classes
COASTAL_HOTSPOTS = [
    {
        "id": "kuala_pahang",
        "name": "Kuala Pahang Estuary",
        "lat": 3.532,
        "lon": 103.461,
        "v_shore": 1.30,
        "shore_vuln_pct": 92,
        "rain_weight": 0.45,
        "sea_weight": 0.30,
        "compound_weight": 0.25,
        "shoreline_class": "Class 3: Flood + Eroding Coast",
        "shoreline_note": "River mouth bottleneck with severe shoreline erosion; high tides block Sungai Pahang outflow.",
    },
    {
        "id": "cherok_paloh",
        "name": "Cherok Paloh Coast",
        "lat": 3.612,
        "lon": 103.380,
        "v_shore": 1.26,
        "shore_vuln_pct": 88,
        "rain_weight": 0.35,
        "sea_weight": 0.40,
        "compound_weight": 0.25,
        "shoreline_class": "Class 3: Active Shoreline Retreat",
        "shoreline_note": "Exposed sandy coast with 2019-2025 beach loss; vulnerable when heavy rain meets strong waves.",
    },
    {
        "id": "pantai_sepat",
        "name": "Pantai Sepat",
        "lat": 3.705,
        "lon": 103.335,
        "v_shore": 1.22,
        "shore_vuln_pct": 82,
        "rain_weight": 0.30,
        "sea_weight": 0.45,
        "compound_weight": 0.25,
        "shoreline_class": "Class 2: Eroding Shoreline",
        "shoreline_note": "Direct South China Sea exposure where spring tides and monsoon waves accelerate coastal erosion.",
    },
    {
        "id": "kempadang",
        "name": "Kempadang / Tg. Lumpur",
        "lat": 3.752,
        "lon": 103.321,
        "v_shore": 1.18,
        "shore_vuln_pct": 76,
        "rain_weight": 0.45,
        "sea_weight": 0.30,
        "compound_weight": 0.25,
        "shoreline_class": "Class 2/3: Low Urban Coast",
        "shoreline_note": "Low-lying coastal settlements sensitive to monsoon drainage backup during high sea level.",
    },
    {
        "id": "pekan_town",
        "name": "Pekan Riverfront",
        "lat": 3.490,
        "lon": 103.396,
        "v_shore": 1.15,
        "shore_vuln_pct": 70,
        "rain_weight": 0.58,
        "sea_weight": 0.20,
        "compound_weight": 0.22,
        "shoreline_class": "Tidal Riverbank Corridor",
        "shoreline_note": "Lower Sungai Pahang banks where river surges stall when downstream ocean tides peak.",
    },
    {
        "id": "pahang_tua",
        "name": "Pahang Tua Lowlands",
        "lat": 3.561,
        "lon": 103.357,
        "v_shore": 1.10,
        "shore_vuln_pct": 62,
        "rain_weight": 0.65,
        "sea_weight": 0.15,
        "compound_weight": 0.20,
        "shoreline_class": "Class 1: Floodplain Basin",
        "shoreline_note": "Inland river plain driven primarily by sustained monsoon rainfall and Sungai Pahang overflow.",
    },
]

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


def _build_current_sar_flood_layer(aoi):
    """Detect current/recent floodwater from the latest Sentinel-1 SAR pass vs dry-season baseline."""
    try:
        now_utc = datetime.now(timezone.utc)
        end_str = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
        recent_start = (now_utc - timedelta(days=21)).strftime("%Y-%m-%d")

        s1_all = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(aoi)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        )

        recent_col = s1_all.filterDate(recent_start, end_str)
        if recent_col.size().getInfo() == 0:
            recent_start = (now_utc - timedelta(days=45)).strftime("%Y-%m-%d")
            recent_col = s1_all.filterDate(recent_start, end_str)
        if recent_col.size().getInfo() == 0:
            return None, "No recent pass"

        latest_img = recent_col.sort("system:time_start", False).first()
        latest_ts = latest_img.get("system:time_start").getInfo()
        orbit = latest_img.get("orbitProperties_pass").getInfo()
        pass_date = (
            datetime.fromtimestamp(latest_ts / 1000.0, tz=timezone.utc)
            .astimezone(MYT)
            .strftime("%Y-%m-%d")
            if latest_ts
            else "Latest"
        )

        if orbit:
            recent_same = recent_col.filter(ee.Filter.eq("orbitProperties_pass", orbit))
        else:
            recent_same = recent_col

        # Ascending sort + mosaic places the most recent radar pass on top
        recent_vv = (
            recent_same.sort("system:time_start", True)
            .select("VV")
            .mosaic()
            .focal_median(50, "circle", "meters")
        )

        # Dry-season baseline (June-August SW Monsoon on Pahang East Coast)
        ref_year = now_utc.year if now_utc.month >= 9 else now_utc.year - 1
        dry_col = s1_all.filterDate(f"{ref_year}-06-01", f"{ref_year}-09-01")
        if orbit:
            dry_col = dry_col.filter(ee.Filter.eq("orbitProperties_pass", orbit))
        if dry_col.size().getInfo() == 0:
            dry_col = s1_all.filterDate(f"{ref_year}-05-01", f"{ref_year}-10-01")

        dry_vv = dry_col.select("VV").median().focal_median(50, "circle", "meters")
        diff_vv = recent_vv.subtract(dry_vv)

        # Mask permanent water (JRC GSW) & ocean/hills (MERIT Hydro is land-only)
        gsw_occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
        not_perm_water = gsw_occ.lt(80)
        hnd = ee.Image("MERIT/Hydro/v1_0_1").select("hnd")
        lowland = hnd.lt(15)

        raw_flood = (
            diff_vv.lt(-2.5)
            .And(recent_vv.lt(-15.0))
            .And(not_perm_water)
            .And(lowland)
            .selfMask()
        )
        clean_flood = raw_flood.updateMask(raw_flood.connectedPixelCount(8, True).gte(4)).clip(aoi)
        url = clean_flood.getMapId({"palette": ["00E5FF"]})["tile_fetcher"].url_format
        return url, pass_date
    except Exception as e:
        print("Current SAR flood layer failed:", e)
        return None, "Unavailable"


def _build_predicted_flood_layer(
    aoi,
    peak_q: float,
    rain_24h: float,
    peak_sea,
    peak_wave,
    thresholds: dict,
):
    """Predict flood extent by scaling the 10 m SVM flood susceptibility & Class 1/3 coastal corridor using HAND + live drivers."""
    try:
        p75 = float(thresholds.get("alert_p75", 1327.9))
        p90 = float(thresholds.get("warning_p90", 1959.7))
        p95 = float(thresholds.get("danger_p95", 2648.1))

        q = float(peak_q or 0.0)
        rain = float(rain_24h or 0.0)
        sea_val = float(peak_sea) if peak_sea is not None else 0.4
        wave_val = float(peak_wave) if peak_wave is not None else 0.8
        coastal_push = round(sea_val + 0.45 * wave_val, 2)

        # Tighter HAND cutoffs (meters) calibrated for Kuantan-Pekan's flat coastal plain
        rain_bonus = min(0.35, rain / 180.0)
        if q < p75:
            ratio = max(0.0, (q - 950.0) / max(1.0, p75 - 950.0))
            watch_hand = round(0.15 * ratio + rain_bonus * 0.5, 2)
            high_hand = 0.0
        elif q < p90:
            ratio = (q - p75) / max(1.0, p90 - p75)
            watch_hand = round(0.45 + 0.45 * ratio + rain_bonus, 2)
            high_hand = round(0.15 + 0.25 * ratio, 2)
        elif q < p95:
            ratio = (q - p90) / max(1.0, p95 - p90)
            watch_hand = round(0.95 + 0.85 * ratio + rain_bonus, 2)
            high_hand = round(0.45 + 0.45 * ratio, 2)
        else:
            excess = min(1.0, (q - p95) / 1000.0)
            watch_hand = round(2.50 + 1.50 * excess + rain_bonus, 2)
            high_hand = round(1.00 + 0.80 * excess, 2)

        merit = ee.Image("MERIT/Hydro/v1_0_1")
        hnd_raw = merit.select("hnd")
        land_mask = hnd_raw.mask()
        hnd = hnd_raw.unmask(99)
        elv = merit.select("elv").unmask(99)

        gsw_occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
        not_perm_water = gsw_occ.lt(80)

        # Constrain predictions to validated 10 m SVM flood susceptibility + Class 1/3 coastal flood belt
        svm_suscept = (
            ee.Image(ASSET_PREFIX + "KuantanPekan_SVM_Flood")
            .select(0)
            .eq(1)
            .unmask(0)
        )
        exposure = (
            ee.Image(ASSET_PREFIX + "KuantanPekan_Exposure_Classes")
            .select(0)
            .unmask(0)
        )
        coastal_flood_belt = exposure.eq(1).Or(exposure.eq(3))
        coastal_dual = exposure.eq(3)

        watch_river = svm_suscept.And(hnd.lte(watch_hand)) if watch_hand > 0.05 else ee.Image(0)
        high_river = svm_suscept.And(hnd.lte(high_hand)) if high_hand > 0.05 else ee.Image(0)

        if coastal_push >= 1.15 or q >= p90:
            watch_coast = coastal_flood_belt.And(hnd.lte(max(0.6, watch_hand))).And(elv.lte(2.2))
        else:
            watch_coast = ee.Image(0)

        if (coastal_push >= 1.35 and q >= p75) or q >= p95:
            high_coast = coastal_dual.And(hnd.lte(max(0.5, high_hand + 0.3))).And(elv.lte(1.8))
        else:
            high_coast = ee.Image(0)

        if q >= p95:
            watch_river = watch_river.Or(svm_suscept)

        pred_class = (
            ee.Image(0)
            .where(watch_river.Or(watch_coast), 1)
            .where(high_river.Or(high_coast), 2)
        )
        pred_masked = pred_class.updateMask(
            pred_class.gt(0).And(not_perm_water).And(land_mask)
        ).clip(aoi)

        url = pred_masked.getMapId(
            {"min": 1, "max": 2, "palette": ["FB923C", "EF4444"]}
        )["tile_fetcher"].url_format
        return url, watch_hand
    except Exception as e:
        print("Predicted flood layer failed:", e)
        return None, None


@app.get("/api/gee-layers")
def get_gee_layers():
    if not gee_initialized:
        return {"error": "GEE service account not initialized. Set GEE_KEY_JSON secret."}

    now = time.time()
    if gee_cache["data"] and now < gee_cache["expires"]:
        return gee_cache["data"]

    try:
        aoi = ee.Geometry.Rectangle([103.18, 3.44, 103.50, 3.92])

        # Pull current live forecast parameters so the Predicted Flood layer matches live data
        live_tele = get_telemetry_and_forecast()
        thresholds = model_meta.get("thresholds_m3s", {})
        drivers = (live_tele.get("compound_live") or {}).get("drivers_now", {}) if isinstance(live_tele, dict) else {}
        peak_q = live_tele.get("peak_7d_m3s", 1400.0) if isinstance(live_tele, dict) else 1400.0
        rain_24h = drivers.get("rain_next_24h_mm", 0.0)
        peak_sea = drivers.get("peak_sea_level_24h_m", 0.4)
        peak_wave = drivers.get("peak_wave_24h_m", 0.8)

        cur_flood_url, cur_flood_date = _build_current_sar_flood_layer(aoi)
        pred_flood_url, pred_hand_m = _build_predicted_flood_layer(
            aoi, peak_q, rain_24h, peak_sea, peak_wave, thresholds
        )

        layers = []
        if cur_flood_url:
            layers.append(
                {
                    "key": "current_flood",
                    "label": f"Current Flooded Area (SAR {cur_flood_date})",
                    "url": cur_flood_url,
                    "default_on": True,
                }
            )
        if pred_flood_url:
            layers.append(
                {
                    "key": "predicted_flood",
                    "label": f"Predicted Flood Areas (7d Live, HAND ≤{pred_hand_m}m)",
                    "url": pred_flood_url,
                    "default_on": True,
                }
            )

        static_specs = [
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
                False,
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

        for key, label, img, vis, default_on in static_specs:
            layers.append(
                {
                    "key": key,
                    "label": label,
                    "url": img.getMapId(vis)["tile_fetcher"].url_format,
                    "default_on": default_on,
                }
            )

        payload = {
            "layers": layers,
            "current_flood_date": cur_flood_date,
            "predicted_hand_limit_m": pred_hand_m,
            "satellite_passes": {
                "sentinel1_sar": _latest_pass_myt("COPERNICUS/S1_GRD", aoi),
                "sentinel2_optical": _latest_pass_myt("COPERNICUS/S2_SR_HARMONIZED", aoi),
            },
            "cached_at_myt": datetime.now(MYT).strftime("%Y-%m-%d %H:%M MYT"),
        }
        gee_cache["data"] = payload
        gee_cache["expires"] = now + 1800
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


def _classify_ccfi(score: float) -> dict:
    if score >= 75.0:
        return {"level": "DANGER", "color": "#ef4444"}
    if score >= 55.0:
        return {"level": "WARNING", "color": "#f97316"}
    if score >= 35.0:
        return {"level": "ALERT", "color": "#eab308"}
    return {"level": "NORMAL", "color": "#22c55e"}


def _fetch_weather(lat: float, lon: float, now_hour: datetime):
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "precipitation",
                "current": "temperature_2m,precipitation,wind_speed_10m,wind_gusts_10m",
                "forecast_days": 8,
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
                "forecast_days": 8,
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


def _compute_driver_scores(
    discharge_m3s: float,
    rain_24h_mm: float,
    sea_level_m,
    wave_m,
    thresholds: dict,
):
    danger_p95 = thresholds.get("danger_p95", 2648.1)
    flow_norm = min(1.0, max(0.0, (float(discharge_m3s) - 450.0) / max(1.0, danger_p95 - 450.0)))
    rain_norm = min(1.0, max(0.0, float(rain_24h_mm) / 80.0))
    r_score = min(1.0, 0.58 * flow_norm + 0.42 * rain_norm)

    if sea_level_m is not None:
        sea_norm = min(1.0, max(0.0, (float(sea_level_m) + 0.35) / 1.55))
    else:
        sea_norm = 0.35

    if wave_m is not None:
        wave_norm = min(1.0, max(0.0, float(wave_m) / 2.2))
    else:
        wave_norm = 0.30

    s_score = min(1.0, 0.60 * sea_norm + 0.40 * wave_norm)
    return r_score, s_score


def _dominant_driver(r_score: float, s_score: float, v_shore: float) -> str:
    if r_score >= 0.45 and s_score >= 0.45:
        return "Compound: Rain/River + High Tide on Eroded Coast"
    if r_score >= s_score + 0.14:
        return "Heavy Rainfall & Sungai Pahang Surge"
    if s_score >= r_score + 0.14:
        return "High Sea Level & Waves on Eroded Shoreline"
    if v_shore >= 1.24:
        return "Eroded Shoreline Vulnerability + Tidal Push"
    return "Balanced Rain, Sea Level & Shoreline Exposure"


def _build_compound_prediction(
    cur_q: float,
    precip_map: dict,
    marine_map: dict,
    np_forecast: list,
    now_hour: datetime,
    thresholds: dict,
) -> dict:
    daily_rain = defaultdict(float)
    for t_key, p_val in precip_map.items():
        if len(t_key) >= 10:
            daily_rain[t_key[:10]] += float(p_val or 0.0)

    daily_sea_max = {}
    daily_wave_max = {}
    for t_key, vals in marine_map.items():
        if len(t_key) < 10:
            continue
        d_key = t_key[:10]
        wh, sl = vals
        if sl is not None:
            daily_sea_max[d_key] = max(daily_sea_max.get(d_key, -99.0), float(sl))
        if wh is not None:
            daily_wave_max[d_key] = max(daily_wave_max.get(d_key, -99.0), float(wh))

    rain_next_24h = 0.0
    sea_vals_24h = []
    wave_vals_24h = []
    for i in range(24):
        t_key = (now_hour + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00")
        rain_next_24h += float(precip_map.get(t_key, 0.0) or 0.0)
        wh, sl = marine_map.get(t_key, (None, None))
        if sl is not None:
            sea_vals_24h.append(float(sl))
        if wh is not None:
            wave_vals_24h.append(float(wh))

    live_rain_24h = round(rain_next_24h, 1)
    live_sea_peak = round(max(sea_vals_24h), 2) if sea_vals_24h else None
    live_wave_peak = round(max(wave_vals_24h), 2) if wave_vals_24h else None

    r_now, s_now = _compute_driver_scores(
        cur_q, live_rain_24h, live_sea_peak, live_wave_peak, thresholds
    )

    daily_7d = []
    for idx, fc in enumerate(np_forecast):
        d_str = fc["date"]
        q_val = float(fc["yhat"])
        rain_d = round(daily_rain.get(d_str, float(fc.get("precip_mm", 0.0) or 0.0)), 1)
        sea_d = round(daily_sea_max[d_str], 2) if d_str in daily_sea_max else live_sea_peak
        wave_d = round(daily_wave_max[d_str], 2) if d_str in daily_wave_max else live_wave_peak

        r_d, s_d = _compute_driver_scores(q_val, rain_d, sea_d, wave_d, thresholds)
        ccfi_d = round(min(100.0, (0.45 * r_d + 0.30 * s_d + 0.25 * (r_d * s_d)) * 1.25 * 100.0), 1)
        risk_d = _classify_ccfi(ccfi_d)
        daily_7d.append(
            {
                "date": d_str,
                "horizon_days": idx + 1,
                "discharge_m3s": round(q_val, 1),
                "rain_mm": rain_d,
                "max_sea_level_m": sea_d,
                "max_wave_m": wave_d,
                "rain_river_pct": round(r_d * 100.0, 1),
                "sea_wave_pct": round(s_d * 100.0, 1),
                "ccfi_score": ccfi_d,
                "risk": risk_d,
                "dominant_driver": _dominant_driver(r_d, s_d, 1.25),
            }
        )

    hotspots_out = []
    for hs in COASTAL_HOTSPOTS:
        live_raw = (
            hs["rain_weight"] * r_now
            + hs["sea_weight"] * s_now
            + hs["compound_weight"] * (r_now * s_now)
        ) * hs["v_shore"] * 100.0
        live_score = round(min(100.0, max(0.0, live_raw)), 1)
        live_risk = _classify_ccfi(live_score)

        peak_score = live_score
        peak_date = datetime.now(MYT).strftime("%Y-%m-%d")
        for day_item in daily_7d:
            r_d = day_item["rain_river_pct"] / 100.0
            s_d = day_item["sea_wave_pct"] / 100.0
            d_raw = (
                hs["rain_weight"] * r_d
                + hs["sea_weight"] * s_d
                + hs["compound_weight"] * (r_d * s_d)
            ) * hs["v_shore"] * 100.0
            d_score = round(min(100.0, max(0.0, d_raw)), 1)
            if d_score > peak_score:
                peak_score = d_score
                peak_date = day_item["date"]

        peak_risk = _classify_ccfi(peak_score)
        hotspots_out.append(
            {
                "id": hs["id"],
                "name": hs["name"],
                "lat": hs["lat"],
                "lon": hs["lon"],
                "shoreline_class": hs["shoreline_class"],
                "shoreline_note": hs["shoreline_note"],
                "v_shore": hs["v_shore"],
                "shore_vuln_pct": hs["shore_vuln_pct"],
                "live_score": live_score,
                "live_risk": live_risk,
                "peak_7d_score": peak_score,
                "peak_7d_date": peak_date,
                "peak_7d_risk": peak_risk,
                "dominant_driver": _dominant_driver(r_now, s_now, hs["v_shore"]),
            }
        )

    hotspots_out.sort(key=lambda x: x["peak_7d_score"], reverse=True)
    top_hotspot = hotspots_out[0] if hotspots_out else None
    peak_day = max(daily_7d, key=lambda d: d["ccfi_score"]) if daily_7d else None

    overall_live_score = top_hotspot["live_score"] if top_hotspot else 0.0
    overall_peak_score = peak_day["ccfi_score"] if peak_day else overall_live_score

    return {
        "generated_at_myt": datetime.now(MYT).strftime("%Y-%m-%d %H:%M MYT"),
        "drivers_now": {
            "rain_next_24h_mm": live_rain_24h,
            "discharge_m3s": round(float(cur_q), 1),
            "peak_sea_level_24h_m": live_sea_peak,
            "peak_wave_24h_m": live_wave_peak,
            "rain_river_score_pct": round(r_now * 100.0, 1),
            "sea_wave_score_pct": round(s_now * 100.0, 1),
            "shoreline_vuln_pct": 85,
        },
        "overall_live": {
            "ccfi_score": overall_live_score,
            "risk": _classify_ccfi(overall_live_score),
            "dominant_driver": _dominant_driver(r_now, s_now, 1.25),
            "highest_risk_place": top_hotspot["name"] if top_hotspot else "Kuala Pahang Estuary",
        },
        "overall_peak_7d": {
            "ccfi_score": overall_peak_score,
            "risk": _classify_ccfi(overall_peak_score),
            "peak_date": peak_day["date"] if peak_day else datetime.now(MYT).strftime("%Y-%m-%d"),
            "dominant_driver": peak_day["dominant_driver"] if peak_day else "Monitoring",
        },
        "daily_7d": daily_7d,
        "hotspots": hotspots_out,
    }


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
        compound_live = _build_compound_prediction(
            cur_q, precip_map, marine_map, np_forecast, now_hour, thresholds
        )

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
            "compound_live": compound_live,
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
        telemetry_cache["expires"] = now + 600
        return payload
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@app.get("/api/compound-flood-live")
def get_compound_flood_live():
    """Dedicated live endpoint fusing rainfall, sea level/waves, and GEE shoreline vulnerability."""
    data = get_telemetry_and_forecast()
    if "error" in data:
        return data
    return data.get("compound_live", {})


@app.post("/api/predict-scenario")
def predict_scenario(req: ScenarioRequest):
    """Interactive flood & compound coastal risk prediction linked to live GEE predicted inundation."""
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

    rain_boost = round(extra_rain * 5.8, 1)
    tide_backwater_boost = round(extra_tide * 160.0, 1)

    base_q = float(day_fc["yhat"])
    predicted_q = round(base_q + rain_boost + tide_backwater_boost, 1)
    q10_adj = round(float(day_fc["q10"]) + rain_boost * 0.8 + tide_backwater_boost * 0.7, 1)
    q90_adj = round(float(day_fc["q90"]) + rain_boost * 1.2 + tide_backwater_boost * 1.2, 1)

    live_data = telemetry_cache.get("data") or {}
    daily_list = live_data.get("compound_live", {}).get("daily_7d", [])
    day_live = daily_list[idx] if idx < len(daily_list) else {}
    total_rain = round(float(day_live.get("rain_mm", day_fc.get("precip_mm", 0.0)) or 0.0) + extra_rain, 1)
    base_sea = day_live.get("max_sea_level_m")
    total_sea = round((float(base_sea) if base_sea is not None else 0.5) + extra_tide, 2)
    wave_val = day_live.get("max_wave_m")

    r_sc, s_sc = _compute_driver_scores(predicted_q, total_rain, total_sea, wave_val, thresholds)
    ccfi_score = round(min(100.0, (0.45 * r_sc + 0.30 * s_sc + 0.25 * (r_sc * s_sc)) * 1.25 * 100.0), 1)

    risk = _classify_risk(predicted_q, thresholds)
    compound_alert = predicted_q >= thresholds.get("alert_p75", 1327.9) and (extra_tide >= 0.4 or total_sea >= 0.85)

    # Regenerate dynamic predicted flood map tile when testing custom rain/tide scenarios
    scenario_tile_url = None
    scenario_hand_m = None
    if gee_initialized and (extra_rain > 0 or extra_tide > 0):
        aoi = ee.Geometry.Rectangle([103.18, 3.44, 103.50, 3.92])
        scenario_tile_url, scenario_hand_m = _build_predicted_flood_layer(
            aoi, predicted_q, total_rain, total_sea, wave_val, thresholds
        )

    if risk["level"] == "DANGER":
        zone = "Severe Sungai Pahang Floodplain + Class 3 Dual-Hazard Corridor"
        est_exposure = "Up to 114.42 km² floodplain & 726.27 ha critical dual-hazard coast"
        layers = ["predicted_flood", "current_flood", "exposure", "erosion"]
        radius_m = 4500
        advisory = (
            "Critical flood warning: projected discharge exceeds P95 monsoon danger threshold. "
            "Prioritize evacuation monitoring across Pekan lowland & Kuala Pahang estuary."
        )
    elif risk["level"] == "WARNING":
        zone = "Lower Sungai Pahang Banks + Class 1/3 Coastal Exposure Zones"
        est_exposure = "High risk across 930.44 ha flood-only & 726.27 ha dual-hazard zones"
        layers = ["predicted_flood", "current_flood", "exposure"]
        radius_m = 3400
        advisory = (
            "Flood warning: discharge exceeds P90 threshold. Riverbank overflow and coastal "
            "drainage backwater likely during high tide."
        )
    elif risk["level"] == "ALERT":
        zone = "Pekan River Corridor & Kuala Pahang Estuary"
        est_exposure = "Elevated monitoring across 726.27 ha Class 3 dual-hazard corridor"
        layers = ["predicted_flood", "current_flood", "exposure"]
        radius_m = 2500
        advisory = (
            "Alert level active: discharge exceeds P75 monsoon baseline. Continue hourly "
            "tracking of upstream rainfall and tidal backwater."
        )
    else:
        zone = "Normal Baseline (Pekan / Kuala Pahang Monitoring Corridor)"
        est_exposure = "Routine shoreline erosion monitoring (99.24 ha historical erosion)"
        layers = ["predicted_flood", "current_flood"]
        radius_m = 1600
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
        "ccfi_score": ccfi_score,
        "ccfi_risk": _classify_ccfi(ccfi_score),
        "dominant_driver": _dominant_driver(r_sc, s_sc, 1.25),
        "predicted_flood_tile_url": scenario_tile_url,
        "predicted_hand_limit_m": scenario_hand_m,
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
