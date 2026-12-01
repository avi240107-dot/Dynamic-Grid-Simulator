"""Data loading and leakage-safe feature engineering for hourly load forecasting.

Supports the UCI Individual Household Electric Power Consumption file and
simple timestamp/load CSV files. Power targets are kept in kW.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


def load_hourly_load(path: str | Path, target_column: Optional[str] = None) -> pd.Series:
    """Load minute/sub-hour readings and return hourly mean active power (kW).

    UCI source format: semicolon-separated Date, Time,
    Global_active_power (kW), with '?' denoting missing values.
    Generic CSV format: timestamp/datetime column plus a numeric load column.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download the UCI file and place it at {path}."
        )

    # UCI household file is semicolon-delimited and uses '?' for missing values.
    raw = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False)
    raw.columns = [str(c).strip() for c in raw.columns]

    if {"Date", "Time", "Global_active_power"}.issubset(raw.columns):
        timestamp = pd.to_datetime(
            raw["Date"].astype(str) + " " + raw["Time"].astype(str),
            format="%d/%m/%Y %H:%M:%S", errors="coerce"
        )
        load = pd.to_numeric(raw["Global_active_power"], errors="coerce")
    else:
        timestamp_col = next((c for c in raw.columns if c.lower() in {"timestamp", "datetime", "date_time", "date"}), None)
        if timestamp_col is None:
            raise ValueError("CSV must contain Date+Time (UCI format) or a timestamp/datetime column.")
        if target_column is None:
            candidates = [c for c in raw.columns if c != timestamp_col and c.lower() in {
                "load", "load_kw", "power", "power_kw", "global_active_power", "demand_kw"
            }]
            if not candidates:
                raise ValueError("Could not infer load column. Pass --target-column with its exact name.")
            target_column = candidates[0]
        if target_column not in raw.columns:
            raise ValueError(f"Target column '{target_column}' not found. Available: {list(raw.columns)}")
        timestamp = pd.to_datetime(raw[timestamp_col], errors="coerce")
        load = pd.to_numeric(raw[target_column], errors="coerce")

    frame = pd.DataFrame({"timestamp": timestamp, "load_kw": load}).dropna(subset=["timestamp"])
    frame = frame.set_index("timestamp").sort_index()
    frame = frame.groupby(level=0).mean(numeric_only=True)
    hourly = frame["load_kw"].resample("h").mean()
    # Interpolate only short gaps (up to 3 consecutive hours); longer gaps remain missing.
    hourly = hourly.interpolate(method="time", limit=3, limit_area="inside")
    # Keep long missing intervals as NaN. Dropping them here would compress time
    # and make a 24-row lag no longer mean 24 clock hours.
    hourly = hourly.where(hourly >= 0)
    hourly.name = "load_kw"
    if int(hourly.notna().sum()) < 24 * 10:
        raise ValueError("At least 10 days of usable hourly data are required for lag features and evaluation.")
    return hourly


def make_one_step_features(hourly: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Create features known at time t to forecast the load at time t+1."""
    s = hourly.astype(float).sort_index()
    target = s.shift(-1).rename("target_next_hour_kw")
    target_times = s.index + pd.Timedelta(hours=1)
    X = pd.DataFrame(index=s.index)
    X["load_current_kw"] = s
    X["load_24h_ago_kw"] = s.shift(23)
    X["load_168h_ago_kw"] = s.shift(167)
    X["rolling_mean_24h_kw"] = s.rolling(24, min_periods=24).mean()
    X["rolling_std_24h_kw"] = s.rolling(24, min_periods=24).std()
    X["hour"] = target_times.hour
    X["day_of_week"] = target_times.dayofweek
    X["is_weekend"] = (target_times.dayofweek >= 5).astype(int)
    X["month"] = target_times.month
    X["hour_sin"] = np.sin(2 * np.pi * target_times.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * target_times.hour / 24)
    X["dow_sin"] = np.sin(2 * np.pi * target_times.dayofweek / 7)
    X["dow_cos"] = np.cos(2 * np.pi * target_times.dayofweek / 7)
    valid = X.notna().all(axis=1) & target.notna()
    X = X.loc[valid].copy()
    y = target.loc[valid].copy()
    X.index = target_times[valid]
    y.index = target_times[valid]
    return X, y
