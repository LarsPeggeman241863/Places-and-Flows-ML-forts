"""
pipeline/preprocessing/physio_loader.py — Places & Flows
===========================================================
Load, subsample, and fort-assign GPS + skin conductance data.

Also merges historical weather data when available, excluding
solar_radiation (which proxies time-of-day rather than genuine
landscape light exposure — see config.py for rationale).

Time-of-day is encoded as sin/cos of the hour angle to capture
the circular nature of the 24-hour cycle without introducing
discontinuities (23:00 and 00:00 should be close, not far apart).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import geopandas as gpd

warnings.filterwarnings("ignore")

from config import (
    PHYSIO_DIR, SPATIAL_DIR, BASE_PATH,
    FORT_FILES, WEATHER_COLS, PHYSIO_SUBSAMPLE, ALL_FORTS,
)


def load_physio_data() -> tuple[pd.DataFrame, bool]:
    """
    Load GPS + SCR CSVs, subsample, assign forts, encode time-of-day,
    and optionally merge historical weather.

    Time-of-day encoding
    --------------------
    Raw ``hour`` is converted to circular sin/cos features:
        hour_sin = sin(2π × hour / 24)
        hour_cos = cos(2π × hour / 24)
    This keeps 23:00 and 00:00 adjacent in feature space.

    Weather merge
    -------------
    If ``historical_weather_data.csv`` is present at the project root,
    it is merged by (fort, date, hour).  ``solar_radiation`` is dropped
    even if present — see config.WEATHER_COLS for the rationale.

    Returns
    -------
    df : pd.DataFrame
        Merged DataFrame with fort, hour_sin, hour_cos, and optional
        weather columns.
    has_weather : bool
        True if weather columns were successfully merged.
    """
    print("\n  Loading physiological data...")

    frames = []
    for country in ("BE", "NL"):
        path = PHYSIO_DIR / f"forts_{country}_gps_scr_data.csv"
        if path.exists():
            df = pd.read_csv(path)
            frames.append(df)
            print(f"    {country}: {len(df):,} raw measurements")
        else:
            print(f"    {country}: not found, skipping")

    if not frames:
        raise FileNotFoundError(f"No physio CSV files found in {PHYSIO_DIR}")

    df = pd.concat(frames, ignore_index=True)
    df = df.iloc[::PHYSIO_SUBSAMPLE].reset_index(drop=True)
    print(f"    Subsampled to {len(df):,} (every {PHYSIO_SUBSAMPLE}th sample)")

    # ── Assign each measurement to the nearest fort centroid ──────────
    fort_centers: dict[str, tuple[float, float]] = {}
    for fort, filename in FORT_FILES.items():
        gdf_wgs = gpd.read_file(SPATIAL_DIR / filename).to_crs("EPSG:4326")
        fort_centers[fort] = (
            gdf_wgs.geometry.centroid.y.mean(),
            gdf_wgs.geometry.centroid.x.mean(),
        )

    def assign_fort(lat: float, lon: float) -> str:
        return min(
            fort_centers,
            key=lambda f: (lat - fort_centers[f][0]) ** 2
                        + (lon - fort_centers[f][1]) ** 2,
        )

    df["fort"] = df.apply(
        lambda r: assign_fort(r["latitude"], r["longitude"]), axis=1
    )
    print(f"    Distribution: {dict(df['fort'].value_counts())}")

    # ── Time-of-day circular encoding ─────────────────────────────────
    if "time" in df.columns:
        df["datetime"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
        df["hour"]     = df["datetime"].dt.hour
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        print("    Time-of-day encoded as hour_sin / hour_cos")

    # ── Optional weather merge ─────────────────────────────────────────
    weather_path = BASE_PATH / "historical_weather_data.csv"
    has_weather  = False

    if weather_path.exists():
        print("  Merging weather data...")
        df_w = pd.read_csv(weather_path, parse_dates=["datetime"])
        df_w["date"] = df_w["datetime"].dt.date
        df_w["hour"] = df_w["datetime"].dt.hour

        if "date" not in df.columns:
            df["date"] = df["datetime"].dt.date

        # Only merge the approved weather columns (solar_radiation excluded)
        available_weather = [c for c in WEATHER_COLS if c in df_w.columns]
        df = df.merge(
            df_w[["fort", "date", "hour"] + available_weather],
            on=["fort", "date", "hour"],
            how="left",
        )

        # Explicitly drop solar_radiation if it crept in
        if "solar_radiation" in df.columns:
            df = df.drop(columns=["solar_radiation"])
            print("    Dropped solar_radiation (time-of-day confound)")

        coverage = df["temperature"].notna().mean() if "temperature" in df.columns else 0
        print(f"    Weather coverage: {coverage:.1%}")
        has_weather = True
    else:
        print("  No historical_weather_data.csv — running without weather")

    return df, has_weather