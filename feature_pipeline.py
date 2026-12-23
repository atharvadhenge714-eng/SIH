import os
import numpy as np
import pandas as pd
import requests


def fetch_open_meteo_weather(
    lat: float = 19.0330, lon: float = 73.0297
) -> pd.DataFrame:
    """Fetches daily hyper-local rainfall and temperature history."""
    url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date=2024-01-01&end_date=2026-08-25&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=Asia%2FKolkata"
    try:
        res = requests.get(url, timeout=15).json()
        daily = res.get("daily", {})
        df_weather = pd.DataFrame(
            {
                "date": pd.to_datetime(daily.get("time", [])),
                "temp_max": daily.get("temperature_2m_max", []),
                "temp_min": daily.get("temperature_2m_min", []),
                "rainfall_mm": daily.get("precipitation_sum", []),
            }
        )
        return df_weather
    except Exception as e:
        print(f"Weather fetch fallback: {e}")
        return pd.DataFrame()


def build_full_dataset(df_raw_mandi: pd.DataFrame) -> pd.DataFrame:
    """Merges mandi prices with weather, spatial lags, and macro disruption proxies."""
    df = df_raw_mandi.copy()
    df["date"] = pd.to_datetime(df["date"])

    # 1. Temporal cyclical encoding
    df["day_of_year"] = df["date"].dt.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    # 2. Local price & volume lags
    for lag in [2, 7, 14, 30]:
        df[f"price_lag_{lag}"] = df.groupby(["mandi", "commodity"])[
            "modalPrice"
        ].shift(lag)
        df[f"arrivals_lag_{lag}"] = df.groupby(["mandi", "commodity"])[
            "arrivalsTonnes"
        ].shift(lag)

    df["price_rolling_mean_7"] = (
        df.groupby(["mandi", "commodity"])["modalPrice"]
        .shift(2)
        .rolling(7)
        .mean()
    )
    df["price_rolling_std_7"] = (
        df.groupby(["mandi", "commodity"])["modalPrice"]
        .shift(2)
        .rolling(7)
        .std()
    )

    # 3. Macro & Indirect Proxies (Defaults/Placeholders for missing external feeds)
    if "rainfall_mm" not in df.columns:
        df["rainfall_mm"] = 0.0
    df["rainfall_anomaly_14d"] = (
        df["rainfall_mm"] - df["rainfall_mm"].rolling(14, min_periods=1).mean()
    )

    if "interstate_price_diff" not in df.columns:
        df["interstate_price_diff"] = 0.0

    if "export_bottleneck_impact" not in df.columns:
        df["export_bottleneck_impact"] = 0.0

    if "disaster_severity" not in df.columns:
        df["disaster_severity"] = 0.0

    # Target: Predict price 2 days in future
    df["target_price_tplus2"] = df.groupby(["mandi", "commodity"])[
        "modalPrice"
    ].shift(-2)

    return df.dropna().reset_index(drop=True)