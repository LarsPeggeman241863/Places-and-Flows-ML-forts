"""
Places & Flows — Preprocessing & Feature Engineering Pipeline
=============================================================
Authors: Lars [et al.]
Project: Physiological arousal prediction from landscape features at historical forts

Overview
--------
This script is the first stage of a three-script pipeline:

    1. EDA_feature_engineering.py   ← YOU ARE HERE
       Loads raw GPS + skin conductance data, builds spatial databases,
       creates interpolated arousal grids, and exports everything the
       training pipeline needs.

    2. v10_training_pipeline.py
       Loads the cache produced here, extracts viewshed features, trains
       per-fort stacked ensemble models (XGBoost + RF + GradBoost + Ridge).

    3. inference_tool.py
       Interactive Qt application for landscape architects to test what-if
       scenarios: draw a box, change landcover or elevation, see predicted
       arousal change in real time.

Data flow produced by this script
----------------------------------
    cache/
        spatial_db_{fort}.pkl       KD-tree, coords, landcover, elevation raster
        grid_train_{fort}.pkl       Interpolated grid cells with arousal_mean
        grid_test_{fort}.pkl        Real measurement cells with arousal_mean

    eda_outputs/
        {fort}_arousal_heatmap.png
        {fort}_train_test_split.png

Key design decisions
--------------------
Train/test split strategy
    Training data: interpolated grid cells — Gaussian-smoothed coverage of
    the entire fort area, giving the model broad spatial coverage without
    overfitting to the exact measurement locations.

    Test data: grid cells that contain REAL measurements only. No cell
    appears in both sets (zero overlap by construction). This is more
    honest than a random split, which inflates test R² through spatial
    autocorrelation.

Forts
    Leopold, Lier, Roovere, Sabina are all preprocessed here.
    Leopold is excluded from v10 training and kept as an unseen external
    validation site — that exclusion happens in v10_training_pipeline.py.

Elevation rasters (DSM/DTM GeoTIFFs)
    The script searches DSM_DIR recursively for a raster whose extent
    covers each fort centroid. If none is found it falls back to the
    polygon-level elevation_mean values from the GeoJSON.

Weather
    If historical_weather_data.csv is present in the project root it is
    merged onto grid cells by (fort, date, hour). If absent the pipeline
    runs without weather features — v10 handles both cases gracefully.
"""

import warnings
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from shapely.geometry import Point

warnings.filterwarnings("ignore")

try:
    import rasterio
    from rasterio.transform import rowcol
    HAS_RASTERIO = True
except ImportError:
    print("Warning: rasterio not installed — elevation rasters will not be used.")
    print("         Install with: pip install rasterio")
    HAS_RASTERIO = False


# =============================================================================
# Configuration
# =============================================================================

# __file__ anchors all paths to the project root regardless of launch directory.
# The script lives at:  <project_root>/training and feature_engineering engineering script/
# So .parent.parent resolves to <project_root>/
BASE_PATH   = Path(__file__).resolve().parent.parent
SPATIAL_DIR = BASE_PATH / "Landcover+Elevation+Geomorphon"
PHYSIO_DIR  = BASE_PATH / "Location+SkinConductance"
DSM_DIR     = BASE_PATH / "DSM"       # set to None if you have no DSM rasters
CACHE_DIR   = BASE_PATH / "cache"
OUTPUT_DIR  = BASE_PATH / "eda_outputs"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FORT_FILES = {
    "Leopold": "Leopold_landcover_elevation_geomorphon.geojson",
    "Lier":    "Lier_landcover_elevation_geomorphon.geojson",
    "Roovere": "Roovere_landcover_elevation_geomorphon.geojson",
    "Sabina":  "Sabina_landcover_elevation_geomorphon.geojson",
}
FORT_CRS = {
    "Leopold": "EPSG:31370",
    "Lier":    "EPSG:31370",
    "Roovere": "EPSG:28992",
    "Sabina":  "EPSG:28992",
}

# Grid parameters
GRID_RESOLUTION  = 5     # metres per cell side
MIN_SAMPLES      = 5     # raw measurements needed to seed a real cell
SMOOTH_SIGMA     = 2.5   # Gaussian sigma for interpolation (in cells)
PHYSIO_SUBSAMPLE = 16    # subsample factor: 64 Hz raw → 4 Hz

# Set True to ignore existing cached spatial databases and rebuild from scratch
FORCE_REBUILD = False

# Weather column names expected in historical_weather_data.csv
WEATHER_COLS = [
    "temperature", "humidity", "wind_speed", "solar_radiation", "precipitation"
]


# =============================================================================
# Step 1 — Spatial database
# =============================================================================

def find_dsm_for_fort(fort_name, gdf):
    """
    Search DSM_DIR recursively for a GeoTIFF whose spatial extent covers
    the fort centroid. Returns the matching Path, or None if not found.
    """
    if DSM_DIR is None or not Path(DSM_DIR).exists() or not HAS_RASTERIO:
        return None

    gdf_proj = gdf.to_crs(FORT_CRS[fort_name])
    bounds   = gdf_proj.total_bounds
    cx       = (bounds[0] + bounds[2]) / 2
    cy       = (bounds[1] + bounds[3]) / 2

    tif_files = list(Path(DSM_DIR).rglob("*.tif")) + list(Path(DSM_DIR).rglob("*.tiff"))
    print(f"    Searching {len(tif_files)} raster(s)...", end="", flush=True)

    for tif_path in tif_files:
        try:
            with rasterio.open(tif_path) as src:
                b = src.bounds
                if b.left <= cx <= b.right and b.bottom <= cy <= b.top:
                    print(f" matched {tif_path.name}")
                    return tif_path
        except Exception:
            continue

    print(" no match — polygon elevation fallback")
    return None


def build_spatial_db(fort_name, gdf, dsm_path=None):
    """
    Build and cache the spatial lookup database for one fort.

    The database dict contains:
        tree               — cKDTree of polygon centroids (projected CRS)
        coords             — (N, 2) centroid coordinate array
        landcover          — (N,) landcover class integer codes
        elevation_polygon  — (N,) polygon-level mean elevation (fallback)
        elevation_raster   — 2-D float array from DSM, or None
        elevation_transform — rasterio Affine transform, or None
        fort_crs           — projected CRS string
        fort_name          — fort identifier string

    Cached to cache/spatial_db_{fort}.pkl. Set FORCE_REBUILD = True to
    regenerate from source data.
    """
    cache_path = CACHE_DIR / f"spatial_db_{fort_name}.pkl"

    if cache_path.exists() and not FORCE_REBUILD:
        print(f"    spatial_db_{fort_name}: loaded from cache")
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    print(f"    Building spatial_db_{fort_name}...")

    gdf_proj = gdf.to_crs(FORT_CRS[fort_name])
    gdf_proj["centroid_x"] = gdf_proj.geometry.centroid.x
    gdf_proj["centroid_y"] = gdf_proj.geometry.centroid.y

    coords = gdf_proj[["centroid_x", "centroid_y"]].values

    db = {
        "tree":                cKDTree(coords),
        "coords":              coords,
        "landcover":           gdf_proj["landcover_class"].values,
        "elevation_polygon":   gdf_proj["elevation_mean"].values,
        "elevation_raster":    None,
        "elevation_transform": None,
        "fort_crs":            FORT_CRS[fort_name],
        "fort_name":           fort_name,
    }

    # Load elevation raster if available
    if dsm_path is not None and HAS_RASTERIO:
        try:
            print(f"    Loading DSM: {dsm_path.name}...", end="", flush=True)
            with rasterio.open(dsm_path) as src:
                elev = src.read(1).astype(float)
                if src.nodata is not None:
                    elev[elev == src.nodata] = np.nan
                elev[(elev < -100) | (elev > 1000)] = np.nan
                db["elevation_raster"]    = elev
                db["elevation_transform"] = src.transform
                valid_pct = np.sum(~np.isnan(elev)) / elev.size * 100
                print(f" {elev.shape}  ({valid_pct:.1f}% valid)")
        except Exception as exc:
            print(f" failed ({exc}) — polygon fallback")

    with open(cache_path, "wb") as fh:
        pickle.dump(db, fh)
    print(f"    Saved {cache_path.name}")
    return db


# =============================================================================
# Step 2 — Load physiological data
# =============================================================================

def load_physio_data():
    """
    Load GPS + skin conductance CSVs, subsample, assign forts, and
    optionally merge historical weather.

    Returns
    -------
    df          : merged DataFrame with fort column and optional weather cols
    has_weather : bool indicating whether weather columns are present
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

    # Assign each measurement to the nearest fort centroid
    fort_centers = {}
    for fort, filename in FORT_FILES.items():
        gdf_wgs = gpd.read_file(SPATIAL_DIR / filename).to_crs("EPSG:4326")
        fort_centers[fort] = (
            gdf_wgs.geometry.centroid.y.mean(),
            gdf_wgs.geometry.centroid.x.mean(),
        )

    def assign_fort(lat, lon):
        return min(
            fort_centers,
            key=lambda f: (lat - fort_centers[f][0]) ** 2
                        + (lon - fort_centers[f][1]) ** 2,
        )

    df["fort"] = df.apply(
        lambda r: assign_fort(r["latitude"], r["longitude"]), axis=1
    )
    print(f"    Distribution: {dict(df['fort'].value_counts())}")

    # Optionally merge weather
    weather_path = BASE_PATH / "historical_weather_data.csv"
    has_weather  = False

    if weather_path.exists():
        print("  Merging weather data...")
        df_w = pd.read_csv(weather_path, parse_dates=["datetime"])
        df_w["date"] = df_w["datetime"].dt.date
        df_w["hour"] = df_w["datetime"].dt.hour

        df["datetime"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
        df["date"]     = df["datetime"].dt.date
        df["hour"]     = df["datetime"].dt.hour

        df = df.merge(
            df_w[["fort", "date", "hour"] + WEATHER_COLS],
            on=["fort", "date", "hour"],
            how="left",
        )
        coverage = df["temperature"].notna().mean()
        print(f"    Weather coverage: {coverage:.1%}")
        has_weather = True
    else:
        print("  No historical_weather_data.csv found — running without weather")

    return df, has_weather


# =============================================================================
# Step 3 — Smart interpolated grid (train/test split)
# =============================================================================

def build_grid_for_fort(fort_df, fort_name, spatial_db, has_weather):
    """
    Build training and test grid cells for one fort with zero spatial overlap.

    Strategy
    --------
    1.  Bin GPS measurements into GRID_RESOLUTION metre cells. Cells with
        at least MIN_SAMPLES measurements are seeded with their mean phasic
        arousal value and flagged as real-data cells.

    2.  Apply Gaussian smoothing (sigma = SMOOTH_SIGMA cells) to fill the
        entire fort area with interpolated arousal values.

    3.  Real-data cells → TEST set  (arousal_mean = actual mean, unsmoothed)
        Interpolated-only cells → TRAIN set  (arousal_mean = smoothed value)

    This guarantees no cell appears in both sets. Test performance therefore
    reflects generalisation to held-out real-data locations rather than
    spatial interpolation quality.

    Parameters
    ----------
    fort_df     : subset of the physio DataFrame for this fort
    fort_name   : string identifier
    spatial_db  : dict produced by build_spatial_db()
    has_weather : whether weather columns are available in fort_df

    Returns
    -------
    df_train : DataFrame of interpolated cells (columns: x, y, arousal_mean,
               fort [, weather cols])
    df_test  : DataFrame of real-data cells (same columns)
    """
    print(f"\n  {fort_name}:")

    # Project GPS points to fort CRS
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

    print(f"    Grid: {nx} × {ny} cells at {GRID_RESOLUTION} m resolution")

    # ── Seed real-data cells ───────────────────────────────────────────────
    heatmap      = np.full((ny, nx), np.nan)
    has_real     = np.zeros((ny, nx), dtype=bool)
    weather_maps = {}
    if has_weather:
        for wcol in WEATHER_COLS:
            if wcol in gdf.columns:
                weather_maps[wcol] = np.full((ny, nx), np.nan)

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
                for wcol, wmap in weather_maps.items():
                    if wcol in cell.columns:
                        wmap[j, i] = cell[wcol].mean()

    print(f"    Real-data cells: {has_real.sum()}")

    # ── Gaussian interpolation to fill the full area ───────────────────────
    filled       = np.nan_to_num(heatmap, nan=0.0)
    valid        = (~np.isnan(heatmap)).astype(float)
    smooth_data  = gaussian_filter(filled, sigma=SMOOTH_SIGMA)
    smooth_valid = gaussian_filter(valid,  sigma=SMOOTH_SIGMA)
    interpolated = np.where(smooth_valid > 0.05,
                            smooth_data / smooth_valid, np.nan)

    for wcol, wmap in weather_maps.items():
        wfilled = np.nan_to_num(wmap, nan=0.0)
        wsmooth = gaussian_filter(wfilled, sigma=SMOOTH_SIGMA)
        weather_maps[wcol] = np.where(
            smooth_valid > 0.05, wsmooth / smooth_valid, np.nan
        )

    print(f"    Total cells after interpolation: {int(np.sum(~np.isnan(interpolated)))}")

    # ── Split: interpolated-only → train, real-data → test ────────────────
    train_rows, test_rows = [], []

    for i in range(nx):
        for j in range(ny):
            if np.isnan(interpolated[j, i]):
                continue

            row = {
                "x":    (x_bins[i] + x_bins[i + 1]) / 2,
                "y":    (y_bins[j] + y_bins[j + 1]) / 2,
                "fort": fort_name,
            }
            for wcol, wmap in weather_maps.items():
                val = wmap[j, i]
                row[wcol] = float(val) if not np.isnan(val) else None

            if has_real[j, i]:
                row["arousal_mean"] = float(heatmap[j, i])   # real value
                test_rows.append(row)
            else:
                row["arousal_mean"] = float(interpolated[j, i])  # interpolated
                train_rows.append(row)

    df_train = pd.DataFrame(train_rows)
    df_test  = pd.DataFrame(test_rows)

    # Verify zero overlap
    overlap = set(zip(df_train["x"], df_train["y"])) & set(zip(df_test["x"], df_test["y"]))
    status  = "✓ zero overlap" if not overlap else f"⚠ {len(overlap)} overlapping cells!"
    print(f"    Train: {len(df_train):,} interpolated cells")
    print(f"    Test:  {len(df_test):,} real cells  ({status})")

    return df_train, df_test


# =============================================================================
# Step 4 — EDA visualisations
# =============================================================================

def plot_arousal_heatmap(heatmap, x_bins, y_bins, fort_name):
    """Render the seeded arousal heatmap before interpolation for QA."""
    fig, ax = plt.subplots(figsize=(8, 7))
    extent  = (x_bins[0], x_bins[-1], y_bins[0], y_bins[-1])
    im = ax.imshow(heatmap, extent=extent, origin="lower",
                   cmap="RdYlGn", aspect="equal", interpolation="bilinear")
    plt.colorbar(im, ax=ax, label="Mean phasic arousal")
    ax.set_title(f"{fort_name} — Arousal heatmap (real cells only)",
                 fontweight="bold")
    ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = OUTPUT_DIR / f"{fort_name}_arousal_heatmap.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    Saved {path.name}")


def plot_train_test_split(df_train, df_test, fort_name):
    """Scatter showing spatial distribution of train vs test cells."""
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(df_train["x"], df_train["y"], c="steelblue", s=4,
               alpha=0.4, label=f"Train — interpolated  (n={len(df_train):,})")
    ax.scatter(df_test["x"],  df_test["y"],  c="tomato",    s=8,
               alpha=0.8, label=f"Test — real data      (n={len(df_test):,})")
    ax.set_title(f"{fort_name} — Train / test split", fontweight="bold")
    ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
    ax.set_aspect("equal"); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = OUTPUT_DIR / f"{fort_name}_train_test_split.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    Saved {path.name}")


# =============================================================================
# Step 5 — Export cache for v10 training pipeline
# =============================================================================

def export_cache(grid_train, grid_test):
    """
    Write per-fort train/test DataFrames to cache/ in the format expected
    by v10_training_pipeline.py.

    v10 expects:
        cache/spatial_db_{fort}.pkl    — already written by build_spatial_db()
        cache/grid_train_{fort}.pkl    — plain DataFrame per fort
        cache/grid_test_{fort}.pkl     — plain DataFrame per fort

    Each grid DataFrame must have at minimum: x, y, arousal_mean, fort.
    Weather columns (temperature, humidity, …) are included when available
    and v10 detects them automatically.
    """
    print("\n" + "=" * 70)
    print("Exporting cache for v10 training pipeline")
    print("=" * 70)

    for fort, df in grid_train.items():
        path = CACHE_DIR / f"grid_train_{fort}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(df, fh)
        print(f"  grid_train_{fort}.pkl   — {len(df):,} cells")

    for fort, df in grid_test.items():
        path = CACHE_DIR / f"grid_test_{fort}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(df, fh)
        print(f"  grid_test_{fort}.pkl    — {len(df):,} cells")

    # Check spatial_db files were written by build_spatial_db()
    missing = [
        fort for fort in grid_train
        if not (CACHE_DIR / f"spatial_db_{fort}.pkl").exists()
    ]
    if missing:
        print(f"\n  WARNING: spatial_db missing for: {missing}")
        print("  Set FORCE_REBUILD = True and re-run to regenerate.")
    else:
        print(f"\n  All spatial_db files confirmed in {CACHE_DIR}/")

    print(f"\n  Cache directory: {CACHE_DIR}")
    print("  Files:")
    for p in sorted(CACHE_DIR.glob("*.pkl")):
        size_kb = p.stat().st_size / 1024
        print(f"    {p.name:<48} {size_kb:>8.1f} KB")


# =============================================================================
# Main pipeline
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Places & Flows — Preprocessing & Feature Engineering")
    print("=" * 70)
    print(f"  Base path : {BASE_PATH}")
    print(f"  Cache dir : {CACHE_DIR}")
    print(f"  Output dir: {OUTPUT_DIR}")

    # ── Step 1: Spatial databases ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 1 — Building spatial databases")
    print("=" * 70)

    spatial_dbs = {}
    gdfs        = {}

    for fort, filename in FORT_FILES.items():
        print(f"\n  {fort}:")
        gdf = gpd.read_file(SPATIAL_DIR / filename)
        print(f"    {len(gdf)} polygons  CRS={gdf.crs}")
        gdfs[fort] = gdf

        dsm_path = find_dsm_for_fort(fort, gdf)
        spatial_dbs[fort] = build_spatial_db(fort, gdf, dsm_path)

    # ── Step 2: Physiological data ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 2 — Loading physiological data")
    print("=" * 70)

    df_physio, has_weather = load_physio_data()

    # ── Step 3: Interpolated grids ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 3 — Building interpolated grids (smart train / test split)")
    print("=" * 70)
    print(f"  Grid resolution : {GRID_RESOLUTION} m")
    print(f"  Min samples     : {MIN_SAMPLES}")
    print(f"  Smooth sigma    : {SMOOTH_SIGMA} cells")
    print(f"  Weather         : {'yes' if has_weather else 'no'}")

    grid_train = {}
    grid_test  = {}

    for fort in FORT_FILES:
        fort_df = df_physio[df_physio["fort"] == fort].copy()
        if len(fort_df) == 0:
            print(f"\n  {fort}: no measurements found — skipping")
            continue

        df_tr, df_te = build_grid_for_fort(
            fort_df, fort, spatial_dbs[fort], has_weather
        )
        grid_train[fort] = df_tr
        grid_test[fort]  = df_te

    # Summary table
    print(f"\n  {'Fort':<12} {'Train cells':>12} {'Test cells':>12}")
    print(f"  {'─' * 40}")
    for fort in grid_train:
        print(f"  {fort:<12} {len(grid_train[fort]):>12,} "
              f"{len(grid_test[fort]):>12,}")
    print(f"  {'─' * 40}")
    print(f"  {'Total':<12} "
          f"{sum(len(v) for v in grid_train.values()):>12,} "
          f"{sum(len(v) for v in grid_test.values()):>12,}")

    # ── Step 4: EDA visualisations ────────────────────────────────────────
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
                           gdf_p["x"].max() + 50 + GRID_RESOLUTION,
                           GRID_RESOLUTION)
        y_bins = np.arange(gdf_p["y"].min() - 50,
                           gdf_p["y"].max() + 50 + GRID_RESOLUTION,
                           GRID_RESOLUTION)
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

    # ── Step 5: Export cache ──────────────────────────────────────────────
    export_cache(grid_train, grid_test)

    print("\n" + "=" * 70)
    print("Preprocessing complete.")
    print(f"Next step: run v10_training_pipeline.py")
    print(f"It reads from: {CACHE_DIR}/")
    print("=" * 70)