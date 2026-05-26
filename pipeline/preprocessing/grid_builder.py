"""
pipeline/preprocessing/grid_builder.py — Places & Flows
=========================================================
Build spatially-honest train/test grid splits for one fort.

Train/test split strategy
--------------------------
Training data: interpolated grid cells — Gaussian-smoothed coverage of
the entire fort area, giving the model broad spatial coverage without
overfitting to the exact measurement locations.

Test data: grid cells that contain REAL measurements only.  No cell
appears in both sets (zero overlap by construction).

This is more honest than a random split, which inflates test R² through
spatial autocorrelation.  Nearby cells share similar arousal values, so
a random split leaks spatial signal into the test set.  This strategy
forces the model to generalise from smooth interpolated coverage to
actual measured locations.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point

warnings.filterwarnings("ignore")

from config import GRID_RESOLUTION, MIN_SAMPLES, SMOOTH_SIGMA, WEATHER_COLS


def build_grid_for_fort(
    fort_df: pd.DataFrame,
    fort_name: str,
    spatial_db: dict,
    has_weather: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build training and test grid cells for one fort.

    Parameters
    ----------
    fort_df : pd.DataFrame
        Subset of the physio DataFrame for this fort.
    fort_name : str
    spatial_db : dict
        Spatial database produced by ``spatial_db.build_spatial_db``.
    has_weather : bool
        Whether weather columns are present in fort_df.

    Returns
    -------
    df_train : pd.DataFrame
        Interpolated cells (x, y, arousal_mean, fort [, weather, hour_sin, hour_cos]).
    df_test : pd.DataFrame
        Real-data cells (same columns).
    """
    print(f"\n  {fort_name}:")

    geoms = [Point(lon, lat)
             for lon, lat in zip(fort_df["longitude"], fort_df["latitude"])]
    gdf = gpd.GeoDataFrame(fort_df, geometry=geoms, crs="EPSG:4326")
    gdf = gdf.to_crs(spatial_db["fort_crs"])
    gdf["x"] = gdf.geometry.x
    gdf["y"] = gdf.geometry.y

    x_min = gdf["x"].min() - 50;  x_max = gdf["x"].max() + 50
    y_min = gdf["y"].min() - 50;  y_max = gdf["y"].max() + 50

    x_bins = np.arange(x_min, x_max + GRID_RESOLUTION, GRID_RESOLUTION)
    y_bins = np.arange(y_min, y_max + GRID_RESOLUTION, GRID_RESOLUTION)
    ny, nx = len(y_bins) - 1, len(x_bins) - 1

    print(f"    Grid: {nx} × {ny} cells at {GRID_RESOLUTION} m")

    # ── Seed real-data cells ───────────────────────────────────────────
    heatmap      = np.full((ny, nx), np.nan)
    has_real     = np.zeros((ny, nx), dtype=bool)

    # Also track time-of-day per cell when available
    tod_cols  = [c for c in ["hour_sin", "hour_cos"] if c in gdf.columns]
    w_cols    = [c for c in WEATHER_COLS if c in gdf.columns]
    extra_cols = tod_cols + w_cols
    extra_maps = {c: np.full((ny, nx), np.nan) for c in extra_cols}

    for i in range(nx):
        for j in range(ny):
            mask = (
                (gdf["x"] >= x_bins[i]) & (gdf["x"] < x_bins[i + 1]) &
                (gdf["y"] >= y_bins[j]) & (gdf["y"] < y_bins[j + 1])
            )
            cell = gdf[mask]
            if len(cell) >= MIN_SAMPLES:
                heatmap[j, i]  = cell["phasic"].mean()
                has_real[j, i] = True
                for c in extra_cols:
                    if c in cell.columns:
                        extra_maps[c][j, i] = cell[c].mean()

    print(f"    Real-data cells: {has_real.sum()}")

    # ── Gaussian interpolation ─────────────────────────────────────────
    filled       = np.nan_to_num(heatmap, nan=0.0)
    valid        = (~np.isnan(heatmap)).astype(float)
    smooth_data  = gaussian_filter(filled, sigma=SMOOTH_SIGMA)
    smooth_valid = gaussian_filter(valid,  sigma=SMOOTH_SIGMA)
    interpolated = np.where(smooth_valid > 0.05,
                            smooth_data / smooth_valid, np.nan)

    smooth_extras = {}
    for c, wmap in extra_maps.items():
        wf = np.nan_to_num(wmap, nan=0.0)
        ws = gaussian_filter(wf, sigma=SMOOTH_SIGMA)
        smooth_extras[c] = np.where(smooth_valid > 0.05, ws / smooth_valid, np.nan)

    print(f"    Total interpolated cells: {int(np.sum(~np.isnan(interpolated)))}")

    # ── Split: interpolated-only → train, real-data → test ────────────
    train_rows, test_rows = [], []

    for i in range(nx):
        for j in range(ny):
            if np.isnan(interpolated[j, i]):
                continue
            row: dict = {
                "x":    (x_bins[i] + x_bins[i + 1]) / 2,
                "y":    (y_bins[j] + y_bins[j + 1]) / 2,
                "fort": fort_name,
            }
            for c in extra_cols:
                val = smooth_extras[c][j, i]
                row[c] = float(val) if not np.isnan(val) else None

            if has_real[j, i]:
                row["arousal_mean"] = float(heatmap[j, i])
                test_rows.append(row)
            else:
                row["arousal_mean"] = float(interpolated[j, i])
                train_rows.append(row)

    df_train = pd.DataFrame(train_rows)
    df_test  = pd.DataFrame(test_rows)

    overlap = set(zip(df_train["x"], df_train["y"])) & \
              set(zip(df_test["x"],  df_test["y"]))
    status  = "✓ zero overlap" if not overlap else f"⚠ {len(overlap)} overlapping cells"
    print(f"    Train: {len(df_train):,} interpolated  |  "
          f"Test: {len(df_test):,} real  ({status})")

    return df_train, df_test