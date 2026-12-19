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


def main():
    with open(META_PATH, "r") as f:
        meta = json.load(f)

    river_lat = meta.get("river_lat", 3.525)
    river_lon = meta.get("river_lon", 103.325)
    weather_lat = meta.get("weather_lat", 3.53)
    weather_lon = meta.get("weather_lon", 103.42)

    print("Fetching Open-Meteo weather and GloFAS discharge...")
    w_resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": weather_lat,
            "longitude": weather_lon,
            "hourly": (
                "precipitation,soil_moisture_0_to_1cm,"
                "soil_moisture_1_to_3cm,soil_moisture_3_to_9cm"
            ),
            "past_days": 14,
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

    f_resp = requests.get(
        "https://flood-api.open-meteo.com/v1/flood",
        params={
            "latitude": river_lat,
            "longitude": river_lon,
            "daily": "river_discharge",
            "past_days": 14,
            "forecast_days": 8,
            "timezone": "GMT",
        },
        timeout=30,
    )
    f_resp.raise_for_status()
    q_df = pd.DataFrame(f_resp.json()["daily"])
    q_df["ds"] = pd.to_datetime(q_df["time"])
    q_df["river_discharge"] = pd.to_numeric(q_df["river_discharge"], errors="coerce")

    today_myt = pd.Timestamp(datetime.now(MYT).date())
    hist_q = q_df[(q_df["ds"] <= today_myt) & (q_df["river_discharge"].notna())].copy()
    last_obs_date = hist_q["ds"].max()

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

    payload = {
        "generated_at_myt": datetime.now(MYT).strftime("%Y-%m-%d %H:%M MYT"),
        "forecast_7d": forecast_7d,
    }
    os.makedirs("models", exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved {OUT_PATH} ({len(forecast_7d)} days, generated {payload['generated_at_myt']})")


if __name__ == "__main__":
    main()