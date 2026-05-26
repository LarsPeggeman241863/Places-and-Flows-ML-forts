"""
run_preprocessing.py — Places & Flows
=======================================
Entry point for Stage 1: data preprocessing and grid construction.

Outputs
-------
    data/cache/spatial_db_{fort}.pkl
    data/cache/grid_train_{fort}.pkl
    data/cache/grid_test_{fort}.pkl
    outputs/eda_outputs/{fort}/

Run from the pipeline/ directory:
    cd pipeline
    python run_preprocessing.py
"""

import sys
from pathlib import Path


# Ensure pipeline/ is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import geopandas as gpd
from shapely.geometry import Point

from config import (
    BASE_PATH, CACHE_DIR, OUTPUT_DIR, SPATIAL_DIR,
    ALL_FORTS, FORT_FILES, GRID_RESOLUTION, MIN_SAMPLES, SMOOTH_SIGMA,
)
from preprocessing.spatial_db   import find_dsm_for_fort, build_spatial_db
from preprocessing.physio_loader import load_physio_data
from preprocessing.grid_builder  import build_grid_for_fort
from preprocessing.visualisation import plot_arousal_heatmap, plot_train_test_split
from preprocessing.cache_export  import export_cache


def main():
    print("=" * 70)
    print("Places & Flows — Preprocessing Pipeline")
    print("=" * 70)
    print(f"  Base  : {BASE_PATH}")
    print(f"  Cache : {CACHE_DIR}")
    print(f"  Output: {OUTPUT_DIR}")

    # ── Step 1: Spatial databases ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 1 — Spatial databases")
    print("=" * 70)

    spatial_dbs, gdfs = {}, {}
    for fort in ALL_FORTS:
        print(f"\n  {fort}:")
        gdf = gpd.read_file(SPATIAL_DIR / FORT_FILES[fort])
        print(f"    {len(gdf)} polygons  CRS={gdf.crs}")
        gdfs[fort]        = gdf
        dsm               = find_dsm_for_fort(fort, gdf)
        spatial_dbs[fort] = build_spatial_db(fort, gdf, dsm)

    # ── Step 2: Physiological data ─────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 2 — Physiological data")
    print("=" * 70)

    df_physio, has_weather = load_physio_data()

    # ── Step 3: Interpolated grids ─────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 3 — Grid construction")
    print("=" * 70)
    print(f"  Resolution: {GRID_RESOLUTION} m  |  "
          f"Min samples: {MIN_SAMPLES}  |  "
          f"Sigma: {SMOOTH_SIGMA}  |  "
          f"Weather: {'yes' if has_weather else 'no'}")

    grid_train, grid_test = {}, {}
    for fort in ALL_FORTS:
        fort_df = df_physio[df_physio["fort"] == fort].copy()
        if len(fort_df) == 0:
            print(f"\n  {fort}: no measurements — skipping")
            continue
        df_tr, df_te     = build_grid_for_fort(fort_df, fort, spatial_dbs[fort], has_weather)
        grid_train[fort] = df_tr
        grid_test[fort]  = df_te

    # Summary
    print(f"\n  {'Fort':<12} {'Train':>12} {'Test':>10}")
    print(f"  {'─' * 36}")
    for fort in grid_train:
        print(f"  {fort:<12} {len(grid_train[fort]):>12,} {len(grid_test[fort]):>10,}")

    # ── Step 4: EDA visualisations ─────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 4 — EDA visualisations")
    print("=" * 70)

    for fort in grid_train:
        fort_df = df_physio[df_physio["fort"] == fort].copy()
        sdb     = spatial_dbs[fort]

        geoms = [Point(lon, lat)
                 for lon, lat in zip(fort_df["longitude"], fort_df["latitude"])]
        gdf_p = gpd.GeoDataFrame(fort_df, geometry=geoms, crs="EPSG:4326")
        gdf_p = gdf_p.to_crs(sdb["fort_crs"])
        gdf_p["x"] = gdf_p.geometry.x
        gdf_p["y"] = gdf_p.geometry.y

        x_bins = np.arange(gdf_p["x"].min() - 50,
                           gdf_p["x"].max() + 50 + GRID_RESOLUTION, GRID_RESOLUTION)
        y_bins = np.arange(gdf_p["y"].min() - 50,
                           gdf_p["y"].max() + 50 + GRID_RESOLUTION, GRID_RESOLUTION)
        ny, nx = len(y_bins) - 1, len(x_bins) - 1
        heatmap = np.full((ny, nx), np.nan)

        for i in range(nx):
            for j in range(ny):
                mask = (
                    (gdf_p["x"] >= x_bins[i]) & (gdf_p["x"] < x_bins[i + 1]) &
                    (gdf_p["y"] >= y_bins[j]) & (gdf_p["y"] < y_bins[j + 1])
                )
                cell = gdf_p[mask]
                if len(cell) >= MIN_SAMPLES:
                    heatmap[j, i] = cell["phasic"].mean()

        print(f"\n  {fort}:")
        plot_arousal_heatmap(heatmap, x_bins, y_bins, fort)
        plot_train_test_split(grid_train[fort], grid_test[fort], fort)

    # ── Step 5: Export cache ───────────────────────────────────────────
    export_cache(grid_train, grid_test)

    print("\n" + "=" * 70)
    print("Preprocessing complete.")
    print(f"Next: run python run_training.py")
    print("=" * 70)


if __name__ == "__main__":
    main()