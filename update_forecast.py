import json
import logging
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from neuralprophet import load as np_load

logging.getLogger("NP").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

MYT = timezone(timedelta(hours=8))
MODEL_PATH = "models/pahang_flood_model.np"
META_PATH = "models/model_meta.json"
OUT_PATH = "models/latest_forecast.json"
LOG_PATH = "models/prediction_log.json"


def classify_risk(q_val: float, thresholds: dict) -> str:
    p75 = thresholds.get("alert_p75", 1327.9)
    p90 = thresholds.get("warning_p90", 1959.7)
    p95 = thresholds.get("danger_p95", 2648.1)
    if q_val >= p95:
        return "DANGER"
    if q_val >= p90:
        return "WARNING"
    if q_val >= p75:
        return "ALERT"
    return "NORMAL"


def run_rolling_5d_check(model, hist_merged: pd.DataFrame, thresholds: dict) -> list:
    """Strictly causal 1-day-ahead verification over the last 5 observed days."""
    results = []
    if len(hist_merged) < 12:
        return results

    n_rows = len(hist_merged)
    start_idx = max(7, n_rows - 5)
    for idx in range(start_idx, n_rows):
        try:
            train_slice = hist_merged.iloc[:idx][
                ["ds", "y", "precip_sum", "soil_moisture", "precip_3d"]
            ].copy()
            target_row = hist_merged.iloc[idx]
            fut_reg = pd.DataFrame({"precip_sum": [float(target_row["precip_sum"])]})
            fut_df = model.make_future_dataframe(
                train_slice, regressors_df=fut_reg, periods=1
            )
            pred_df = model.predict(fut_df)
            yhat = max(0.0, float(pred_df.tail(1)["yhat1"].iloc[0]))
            actual = float(target_row["y"])
            abs_err = abs(yhat - actual)
            pct_err = (abs_err / actual * 100.0) if actual > 0 else 0.0
            acc = max(0.0, 100.0 - pct_err)
            pred_risk = classify_risk(yhat, thresholds)
            act_risk = classify_risk(actual, thresholds)
            results.append(
                {
                    "target_date": pd.Timestamp(target_row["ds"]).strftime("%Y-%m-%d"),
                    "horizon_days": 1,
                    "predicted_m3s": round(yhat, 1),
                    "actual_m3s": round(actual, 1),
                    "abs_error_m3s": round(abs_err, 1),
                    "accuracy_pct": round(acc, 1),
                    "predicted_risk": pred_risk,
                    "actual_risk": act_risk,
                    "risk_match": pred_risk == act_risk,
                    "status": "VERIFIED",
                }
            )
        except Exception as e:
            print(f"Rolling check skipped idx {idx}: {e}")
    return results


def main():
    with open(META_PATH, "r") as f:
        meta = json.load(f)

    thresholds = meta.get("thresholds_m3s", {})
    river_lat = meta.get("river_lat", 3.525)
    river_lon = meta.get("river_lon", 103.325)
    weather_lat = meta.get("weather_lat", 3.53)
    weather_lon = meta.get("weather_lon", 103.42)
    marine_lat, marine_lon = 3.53, 103.50

    print("Fetching Open-Meteo weather, marine, and GloFAS discharge...")
    w_resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": weather_lat,
            "longitude": weather_lon,
            "hourly": (
                "precipitation,soil_moisture_0_to_1cm,"
                "soil_moisture_1_to_3cm,soil_moisture_3_to_9cm"
            ),
            "past_days": 30,
            "forecast_days": 8,
            "timezone": "Asia/Kuala_Lumpur",
        },
        timeout=30,
    )
    w_resp.raise_for_status()
    w_df = pd.DataFrame(w_resp.json()["hourly"])
    w_df["time_dt"] = pd.to_datetime(w_df["time"])

    sm1 = pd.to_numeric(w_df["soil_moisture_0_to_1cm"], errors="coerce")
    sm2 = pd.to_numeric(w_df["soil_moisture_1_to_3cm"], errors="coerce")
    sm3 = pd.to_numeric(w_df["soil_moisture_3_to_9cm"], errors="coerce")
    w_df["soil_moisture"] = ((1 * sm1 + 2 * sm2 + 4 * sm3) / 7.0).fillna(0.35)
    w_df["precipitation"] = pd.to_numeric(w_df["precipitation"], errors="coerce").fillna(0.0)
    w_df["ds"] = w_df["time_dt"].dt.floor("D")

    w_daily = w_df.groupby("ds", as_index=False).agg(
        precip_sum=("precipitation", "sum"),
        soil_moisture=("soil_moisture", "mean"),
    )
    w_daily["precip_3d"] = w_daily["precip_sum"].rolling(3).sum()

    marine_hourly = {}
    try:
        m_resp = requests.get(
            "https://marine-api.open-meteo.com/v1/marine",
            params={
                "latitude": marine_lat,
                "longitude": marine_lon,
                "hourly": "wave_height,sea_level_height_msl",
                "forecast_days": 5,
                "timezone": "Asia/Kuala_Lumpur",
            },
            timeout=30,
        )
        if m_resp.ok:
            mh = m_resp.json().get("hourly", {})
            marine_hourly = {
                t: [wh, sl]
                for t, wh, sl in zip(
                    mh.get("time", []),
                    mh.get("wave_height", []),
                    mh.get("sea_level_height_msl", []),
                )
            }
    except Exception as e:
        print("Marine snapshot skipped:", e)

    f_resp = requests.get(
        "https://flood-api.open-meteo.com/v1/flood",
        params={
            "latitude": river_lat,
            "longitude": river_lon,
            "daily": "river_discharge",
            "past_days": 30,
            "forecast_days": 8,
            "timezone": "GMT",
        },
        timeout=30,
    )
    f_resp.raise_for_status()
    q_df = pd.DataFrame(f_resp.json()["daily"])
    q_df["ds"] = pd.to_datetime(q_df["time"])
    q_df["river_discharge"] = pd.to_numeric(q_df["river_discharge"], errors="coerce")

    now_myt = datetime.now(MYT)
    today_str = now_myt.strftime("%Y-%m-%d")
    now_myt_str = now_myt.strftime("%Y-%m-%d %H:%M MYT")
    today_myt = pd.Timestamp(now_myt.date())

    hist_q = q_df[(q_df["ds"] <= today_myt) & (q_df["river_discharge"].notna())].copy()
    last_obs_date = hist_q["ds"].max()

    obs_lookup = {
        pd.Timestamp(r["ds"]).strftime("%Y-%m-%d"): round(float(r["river_discharge"]), 1)
        for _, r in hist_q.iterrows()
    }

    recent_discharge = [
        {"date": pd.Timestamp(r["ds"]).strftime("%Y-%m-%d"), "y": round(float(r["river_discharge"]), 1)}
        for _, r in hist_q.tail(14).iterrows()
    ]

    hist_merged = (
        pd.merge(hist_q.rename(columns={"river_discharge": "y"}), w_daily, on="ds", how="inner")
        .dropna()
        .sort_values("ds")
        .reset_index(drop=True)
    )

    fut_dates = pd.date_range(last_obs_date + pd.Timedelta(days=1), periods=7, freq="D")
    fut_reg = pd.DataFrame({"ds": fut_dates}).merge(w_daily[["ds", "precip_sum"]], on="ds", how="left")
    fut_reg["precip_sum"] = fut_reg["precip_sum"].fillna(0.0)

    print("Running NeuralProphet 7-day forecast...")
    model = np_load(MODEL_PATH)
    future_df = model.make_future_dataframe(
        hist_merged[["ds", "y", "precip_sum", "soil_moisture", "precip_3d"]],
        regressors_df=fut_reg[["precip_sum"]],
        periods=7,
    )
    pred = model.predict(future_df)
    tail = pred.tail(7).reset_index(drop=True)

    glofas_lookup = dict(zip(q_df["ds"].dt.strftime("%Y-%m-%d"), q_df["river_discharge"]))
    forecast_7d = []
    for i in range(7):
        h = i + 1
        ds_str = pd.Timestamp(tail.loc[i, "ds"]).strftime("%Y-%m-%d")
        yhat = max(0.0, float(tail.loc[i, f"yhat{h}"]))
        low_col = next((c for c in tail.columns if c.startswith(f"yhat{h} ") and "10" in c), None)
        high_col = next((c for c in tail.columns if c.startswith(f"yhat{h} ") and "90" in c), None)
        q10 = max(0.0, float(tail.loc[i, low_col])) if low_col else round(yhat * 0.85, 1)
        q90 = max(yhat, float(tail.loc[i, high_col])) if high_col else round(yhat * 1.15, 1)
        g_val = glofas_lookup.get(ds_str)
        forecast_7d.append(
            {
                "date": ds_str,
                "yhat": round(yhat, 1),
                "q10": round(q10, 1),
                "q90": round(q90, 1),
                "glofas": round(float(g_val), 1) if pd.notna(g_val) else None,
                "precip_mm": round(float(fut_reg.loc[i, "precip_sum"]), 1),
            }
        )

    today_prefix = now_myt.strftime("%Y-%m-%dT00:00")
    weather_hourly = {
        t: round(float(p), 2)
        for t, p in zip(w_df["time"], w_df["precipitation"])
        if t >= today_prefix
    }

    payload = {
        "generated_at_myt": now_myt_str,
        "forecast_7d": forecast_7d,
        "recent_discharge": recent_discharge,
        "marine_hourly": marine_hourly,
        "weather_hourly": weather_hourly,
    }
    os.makedirs("models", exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    # Update persistent prospective prediction log
    log_data = {"last_updated_myt": now_myt_str, "prospective_log": [], "rolling_5d_verification": []}
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH, "r") as f:
                log_data = json.load(f)
        except Exception:
            pass

    prospective = log_data.get("prospective_log", [])

    # 1. Reconcile any past prospective predictions whose target date has now arrived
    for entry in prospective:
        t_date = entry.get("target_date")
        if t_date in obs_lookup:
            actual = obs_lookup[t_date]
            pred_val = float(entry["predicted_m3s"])
            abs_err = abs(pred_val - actual)
            pct_err = (abs_err / actual * 100.0) if actual > 0 else 0.0
            acc = max(0.0, 100.0 - pct_err)
            act_risk = classify_risk(actual, thresholds)
            entry["actual_m3s"] = actual
            entry["actual_risk"] = act_risk
            entry["abs_error_m3s"] = round(abs_err, 1)
            entry["accuracy_pct"] = round(acc, 1)
            entry["risk_match"] = entry.get("predicted_risk") == act_risk
            entry["status"] = "VERIFIED"
            if not entry.get("verified_at_myt"):
                entry["verified_at_myt"] = now_myt_str

    # 2. Lock in today's prospective Day +1, Day +3, and Day +7 predictions
    for idx in [0, 2, 6]:
        if idx < len(forecast_7d):
            fc = forecast_7d[idx]
            h_days = idx + 1
            new_entry = {
                "issued_date": today_str,
                "issued_at_myt": now_myt_str,
                "target_date": fc["date"],
                "horizon_days": h_days,
                "predicted_m3s": fc["yhat"],
                "q10": fc["q10"],
                "q90": fc["q90"],
                "predicted_risk": classify_risk(fc["yhat"], thresholds),
                "actual_m3s": None,
                "actual_risk": None,
                "abs_error_m3s": None,
                "accuracy_pct": None,
                "risk_match": None,
                "status": "PENDING",
            }
            existing_idx = next(
                (
                    k
                    for k, e in enumerate(prospective)
                    if e.get("issued_date") == today_str
                    and e.get("target_date") == fc["date"]
                    and e.get("horizon_days") == h_days
                ),
                None,
            )
            if existing_idx is not None:
                prospective[existing_idx] = new_entry
            else:
                prospective.append(new_entry)

    # Keep the latest 90 logged rows sorted newest target date first
    prospective = sorted(
        prospective, key=lambda x: (x.get("target_date", ""), x.get("issued_date", "")), reverse=True
    )[:90]

    print("Running 5-day causal verification check...")
    rolling_5d = run_rolling_5d_check(model, hist_merged, thresholds)

    log_data = {
        "last_updated_myt": now_myt_str,
        "prospective_log": prospective,
        "rolling_5d_verification": list(reversed(rolling_5d)),
    }
    with open(LOG_PATH, "w") as f:
        json.dump(log_data, f, indent=2)

    print(
        f"Saved {OUT_PATH} & {LOG_PATH} "
        f"(prospective={len(prospective)}, rolling_5d={len(rolling_5d)})"
    )


if __name__ == "__main__":
    main()
