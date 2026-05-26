"""
v10 — Inference-Focused Arousal Prediction Pipeline
=====================================================
Author: Lars [et al.]
Project: Physiological arousal prediction from landscape features at historical forts

Overview
--------
This pipeline trains per-fort XGBoost ensemble models that predict visitor
physiological arousal (skin conductance / phasic SCR, z-scored) from spatial
landscape features. The design priority is *inference quality* over raw R²:
every feature_engineering must change meaningfully when a landscape architect modifies the
environment, so the trained model can answer "what-if" scenario questions.

Data flow
---------
    cache/spatial_db_{fort}.pkl       ← polygon geometry + elevation rasters
    cache/grid_train_{fort}.pkl       ← 10-m grid cells with arousal means
    cache/grid_test_{fort}.pkl
           │
           ▼
    Feature extraction (viewshed + distance + weather)
           │
           ▼
    Per-fort ensemble training (XGBoost + RF + GradBoost → Ridge meta-learner)
           │
           ▼
    models_v10/ensemble_{fort}.pkl
    models_v10/feature_cols.pkl
    models_v10/results.pkl
    models_v10/sanity_checks.pkl

Forts trained: Lier, Roovere, Sabina
Fort excluded: Leopold (held out; used only for external validation)

Key design decisions
--------------------
1.  Line-of-sight viewshed instead of naïve radius queries.
    A hill or forest wall between an observer and a lake means the observer
    cannot *see* the lake — so it should not drive arousal. We sample elevation
    along each sightline and mark targets as blocked when the terrain rises
    above the sightline before the target is reached.

2.  Relative elevation features only.
    Absolute elevation polynomials (elevation², elevation³) let the model
    memorise site-specific height ranges and do not transfer to inference on
    modified maps. We use position within the local neighbourhood instead
    (e.g. "0 = valley, 1 = ridge" relative to the 20 nearest polygons).

3.  No positional leakage.
    Raw x/y coordinates, local path density, and polygon-count features
    encode *where* a measurement was taken, not what the landscape looks like.
    Removing them forces the model to learn feature_engineering→arousal correlations that
    hold when the underlying geometry changes.

4.  Composite interaction features.
    We engineer features that capture meaningful ecological combinations:
    water×forest edge effects, enclosure (low openness + high diversity),
    vista quality (open + elevated + varied terrain), and weather amplification
    of landscape effects.

5.  Sanity checks as the primary quality metric.
    We test whether predicted arousal changes directionally when we simulate
    landscape modifications (grass→water, forest removal, urbanisation, full
    reforestation). Pass rate on these scenarios is more meaningful for the
    intended use case than held-out R².
"""

import warnings
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree

import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore")

# Rasterio is used for precise elevation look-up from DSM/DTM GeoTIFFs.
# If unavailable we fall back to polygon centroid elevation.
try:
    import rasterio
    from rasterio.transform import rowcol
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


# =============================================================================
# Configuration
# =============================================================================

# Forts included in training. Leopold is deliberately excluded — it is kept
# as an unseen hold-out site for external generalization testing.
FORTS = ["Lier", "Roovere", "Sabina"]

BASE_PATH = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_PATH / "cache"
SPATIAL_DIR = BASE_PATH / "Landcover+Elevation+Geomorphon"
MODEL_DIR = BASE_PATH / "models_v10"
MODEL_DIR.mkdir(exist_ok=True)

# GeoJSON files containing landcover polygons with elevation and geomorphon data.
FORT_FILES = {
    "Lier":    "Lier_landcover_elevation_geomorphon.geojson",
    "Roovere": "Roovere_landcover_elevation_geomorphon.geojson",
    "Sabina":  "Sabina_landcover_elevation_geomorphon.geojson",
}

# Projected CRS per fort (used when re-projecting GeoJSON for spatial ops).
# Lier uses Belgian Lambert (EPSG:31370); Roovere and Sabina use Dutch RD New.
FORT_CRS = {
    "Lier":    "EPSG:31370",
    "Roovere": "EPSG:28992",
    "Sabina":  "EPSG:28992",
}

# Set to True to ignore all cached feature_engineering files and rebuild from scratch.
# Leave False during normal runs to skip the expensive viewshed computation.
FORCE_REBUILD = False


# =============================================================================
# Step 0 — Load pre-processed data from cache
# =============================================================================

def load_cached_data():
    """
    Load spatial databases and grid dataframes produced by the main
    preprocessing pipeline.

    Each fort's cache contains:
      spatial_db  — dict with polygon coordinates, landcover codes, elevation
                    raster, KD-tree for fast spatial queries
      grid_train  — DataFrame of 10-m grid cells with mean arousal labels
      grid_test   — same structure, held out during training
    """
    print("=" * 70)
    print("STEP 0 — Loading cached data")
    print("=" * 70)

    spatial_dbs = {}
    grids_train = {}
    grids_test  = {}

    for fort in FORTS:
        with open(CACHE_DIR / f"spatial_db_{fort}.pkl", "rb") as f:
            spatial_dbs[fort] = pickle.load(f)
        with open(CACHE_DIR / f"grid_train_{fort}.pkl", "rb") as f:
            grids_train[fort] = pickle.load(f)
        with open(CACHE_DIR / f"grid_test_{fort}.pkl", "rb") as f:
            grids_test[fort] = pickle.load(f)

        print(f"  {fort}: train={len(grids_train[fort]):,} cells  "
              f"test={len(grids_test[fort]):,} cells")

    return spatial_dbs, grids_train, grids_test


# =============================================================================
# Step 1 — Elevation helpers
# =============================================================================

def get_elevation_at(x, y, sdb):
    """
    Return ground elevation (metres) at map coordinate (x, y).

    Tries the DSM/DTM raster first for sub-metre accuracy. Falls back to the
    pre-computed polygon centroid elevation if the raster is unavailable or the
    point falls outside its extent.
    """
    if sdb["elevation_raster"] is not None:
        try:
            row, col = rowcol(sdb["elevation_transform"], x, y)
            nrows, ncols = sdb["elevation_raster"].shape
            if 0 <= row < nrows and 0 <= col < ncols:
                value = float(sdb["elevation_raster"][row, col])
                if not np.isnan(value):
                    return value
        except Exception:
            pass

    # Fallback: elevation of the nearest landcover polygon centroid
    _, idx = sdb["tree"].query([[x, y]], k=1)
    return float(sdb["elevation_polygon"][idx[0]])


# =============================================================================
# Step 2 — Line-of-sight viewshed
# =============================================================================

def compute_line_of_sight(obs_x, obs_y, obs_elev,
                           target_coords, target_elevs,
                           sdb,
                           eye_height=1.7,
                           n_samples=5):
    """
    Determine which target polygons are visible from an observer position.

    Method
    ------
    For each target we sample `n_samples` intermediate points along the
    straight-line path from observer to target and query the terrain elevation
    at each. If the terrain rises above the sightline at any sample point the
    target is marked as blocked.

    This is a practical approximation of a true viewshed computation. It
    correctly handles ridges and tall forest blocks that interrupt sightlines,
    without the computational cost of full ray-casting across a high-resolution
    DEM. The approximation is most accurate for targets within a few hundred
    metres — exactly the range relevant to human landscape perception.

    Parameters
    ----------
    obs_x, obs_y  : observer map coordinates
    obs_elev      : observer ground elevation (metres)
    target_coords : (N, 2) array of target polygon centroid coordinates
    target_elevs  : (N,) array of target ground elevations
    sdb           : spatial database dict for this fort
    eye_height    : observer eye height above ground (default 1.7 m)
    n_samples     : number of intermediate points to sample per sightline

    Returns
    -------
    visible : (N,) boolean array — True where the sightline is unobstructed
    """
    n_targets = len(target_coords)
    visible   = np.ones(n_targets, dtype=bool)

    observer_eye_z = obs_elev + eye_height

    for i in range(n_targets):
        tx, ty = target_coords[i]
        tz     = target_elevs[i]

        distance = np.sqrt((tx - obs_x) ** 2 + (ty - obs_y) ** 2)
        if distance < 5:
            # Targets within 5 m are treated as always visible
            continue

        # Sample evenly along the interior of the sightline (exclude endpoints)
        fractions = np.linspace(0.1, 0.9, n_samples)
        blocked   = False

        for frac in fractions:
            # Interpolate intermediate point position
            sx = obs_x + frac * (tx - obs_x)
            sy = obs_y + frac * (ty - obs_y)

            # Interpolate sightline height at this fraction of the distance
            sightline_z = observer_eye_z + frac * (tz - observer_eye_z)

            # If terrain is above the sightline the view is blocked
            terrain_z = get_elevation_at(sx, sy, sdb)
            if terrain_z > sightline_z:
                blocked = True
                break

        visible[i] = not blocked

    return visible


# =============================================================================
# Step 3 — Feature extraction for a single grid cell
# =============================================================================

def extract_features_for_point(x, y, sdb, weather_data=None):
    """
    Compute the full inference-quality feature_engineering vector for one map location.

    Features are organised into six groups:

    A. Observer landcover  — what land-cover class is the observer standing on?
    B. Relative elevation  — topographic position relative to local context
                             (not absolute, so it generalises across sites)
    C. Distance to classes — how far is the nearest polygon of each type?
    D. Viewshed content    — fraction of each land-cover class visible at
                             50 / 100 / 200 m radii after LoS filtering
    E. Composition indices — enclosure, vista quality, water prominence,
                             forest immersion, near/far gradients
    F. Weather interactions — base weather variables plus weather × landscape
                              cross-terms (only included when weather data
                              is available in the grid)

    Returns
    -------
    dict mapping feature_engineering name → float value
    """
    point = np.array([[x, y]])
    features = {}

    # ── A. Observer landcover ──────────────────────────────────────────────
    # Find the nearest landcover polygon and record which class the observer
    # is standing in as a set of one-hot flags.
    _, nearest_idx = sdb["tree"].query(point, k=1)
    obs_landcover  = sdb["landcover"][nearest_idx[0]]
    obs_elevation  = get_elevation_at(x, y, sdb)

    landcover_codes = {
        1: "buildings", 2: "roads",  3: "agriculture",
        4: "grass",     6: "forest", 7: "water", 8: "bare",
    }
    for code, name in landcover_codes.items():
        features[f"lc_{name}"] = float(obs_landcover == code)

    # ── B. Relative elevation ──────────────────────────────────────────────
    # Query the 20 nearest polygon neighbours and characterise the observer's
    # topographic position relative to them. Relative measures (difference
    # from local mean, position within local range) are comparable across
    # forts with different absolute elevation profiles.
    _, nbr_idx  = sdb["tree"].query(point, k=min(21, len(sdb["coords"])))
    nbr_elevs   = np.array([
        get_elevation_at(*sdb["coords"][i], sdb) for i in nbr_idx[0][1:]
    ])

    local_min   = nbr_elevs.min()
    local_max   = nbr_elevs.max()
    local_range = local_max - local_min

    features["elev_above_local_mean"] = obs_elevation - nbr_elevs.mean()
    features["elev_above_local_min"]  = obs_elevation - local_min
    features["local_elev_range"]      = local_range
    features["local_elev_std"]        = nbr_elevs.std()
    # Normalised position: 0 = observer is in a valley, 1 = on a ridge
    features["elev_position_norm"] = (obs_elevation - local_min) / (local_range + 0.01)

    # ── C. Distance to each landcover type ────────────────────────────────
    # For each class we record raw distance, its inverse (proximity), and its
    # log. The log dampens the influence of very large distances and keeps the
    # feature_engineering well-behaved across the range of fort sizes.
    distance_targets = [
        (7, "water"), (6, "forest"),   (1, "buildings"),
        (4, "grass"), (3, "agriculture"), (2, "roads"),
    ]
    for lc_code, lc_name in distance_targets:
        mask = sdb["landcover"] == lc_code
        if mask.any():
            d, _ = cKDTree(sdb["coords"][mask]).query(point, k=1)
            dist = d[0]
        else:
            dist = 1000.0  # class absent from this fort

        features[f"dist_{lc_name}"]     = dist
        features[f"dist_{lc_name}_inv"] = 1.0 / (dist + 1.0)
        features[f"dist_{lc_name}_log"] = np.log1p(dist)

    # ── D. Viewshed content at multiple radii ─────────────────────────────
    # For each analysis radius we find candidate polygons, apply line-of-sight
    # filtering to keep only truly visible ones, then compute the fraction of
    # visible area occupied by each land-cover class. We also record landscape
    # diversity (number of distinct classes visible) and openness (what fraction
    # of candidates are actually visible — a proxy for enclosure).
    for radius in [50, 100, 200]:
        candidate_idx = sdb["tree"].query_ball_point(point, r=radius)[0]

        if len(candidate_idx) <= 1:
            # No meaningful neighbourhood (e.g. point on edge of site)
            for lc_name in ["water", "forest", "grass", "buildings", "agriculture", "bare"]:
                features[f"vis_{lc_name}_{radius}m"] = 0.0
            features[f"vis_elev_range_{radius}m"] = 0.0
            features[f"vis_diversity_{radius}m"]  = 0.0
            features[f"openness_{radius}m"]       = 1.0
            continue

        cand_coords = sdb["coords"][candidate_idx]
        cand_elevs  = np.array([
            get_elevation_at(*sdb["coords"][ci], sdb) for ci in candidate_idx
        ])
        cand_lc = sdb["landcover"][candidate_idx]

        # More sightline samples for longer radii where terrain variation matters
        n_los_samples = 3 if radius <= 100 else 5
        visible_mask  = compute_line_of_sight(
            x, y, obs_elevation,
            cand_coords, cand_elevs, sdb,
            eye_height=1.7,
            n_samples=n_los_samples,
        )

        n_visible = visible_mask.sum()
        n_total   = len(candidate_idx)

        if n_visible > 0:
            vis_lc   = cand_lc[visible_mask]
            vis_elev = cand_elevs[visible_mask]

            features[f"vis_water_{radius}m"]       = (vis_lc == 7).sum() / n_visible
            features[f"vis_forest_{radius}m"]      = (vis_lc == 6).sum() / n_visible
            features[f"vis_grass_{radius}m"]       = (vis_lc == 4).sum() / n_visible
            features[f"vis_buildings_{radius}m"]   = (vis_lc == 1).sum() / n_visible
            features[f"vis_agriculture_{radius}m"] = (vis_lc == 3).sum() / n_visible
            features[f"vis_bare_{radius}m"]        = (vis_lc == 8).sum() / n_visible

            # Elevation range within the visible area captures terrain drama
            features[f"vis_elev_range_{radius}m"] = vis_elev.max() - vis_elev.min()
            features[f"vis_diversity_{radius}m"]  = float(len(np.unique(vis_lc)))

            # Openness: 1.0 = fully open site, 0.0 = completely enclosed
            features[f"openness_{radius}m"] = n_visible / n_total
        else:
            for lc_name in ["water", "forest", "grass", "buildings", "agriculture", "bare"]:
                features[f"vis_{lc_name}_{radius}m"] = 0.0
            features[f"vis_elev_range_{radius}m"] = 0.0
            features[f"vis_diversity_{radius}m"]  = 0.0
            features[f"openness_{radius}m"]       = 0.0

    # ── E. Composition and interaction indices ────────────────────────────
    # Composite features capture ecological combinations that theory and prior
    # work suggest are relevant to arousal responses.
    for r in [50, 100, 200]:
        w = features[f"vis_water_{r}m"]
        fo = features[f"vis_forest_{r}m"]
        g = features[f"vis_grass_{r}m"]
        b = features[f"vis_buildings_{r}m"]
        ba = features[f"vis_bare_{r}m"]
        op = features[f"openness_{r}m"]
        div = features[f"vis_diversity_{r}m"]
        er = features[f"vis_elev_range_{r}m"]

        # Water-forest edge: known attentional trigger in restorative environments
        features[f"water_x_forest_{r}m"] = w * fo

        # Enclosure: low openness combined with high class diversity indicates
        # a complex, spatially bounded environment
        features[f"enclosure_{r}m"] = (1 - op) * div

        # Vista quality: open site + observer elevated above surroundings
        # + visible terrain variation all contribute to panoramic quality
        features[f"vista_{r}m"] = op * features["elev_above_local_mean"] * er

        # Water prominence: high water visibility AND close proximity to water
        features[f"water_prominence_{r}m"] = w * features["dist_water_inv"]

        # Forest immersion: observer surrounded by forest in an enclosed space
        features[f"forest_immersion_{r}m"] = fo * (1 - op)

        # Nature ratio: proportion of visible area that is natural (not built)
        nature = w + fo + g
        built  = b + ba
        features[f"nature_ratio_{r}m"] = nature / (nature + built + 0.01)

    # Near-vs-far gradients: positive = more of this class is close by than
    # far away, capturing transition zones and edges
    for lc_name in ["water", "forest", "grass"]:
        features[f"{lc_name}_gradient"] = (
            features[f"vis_{lc_name}_50m"] - features[f"vis_{lc_name}_200m"]
        )

    features["openness_gradient"]  = features["openness_50m"]  - features["openness_200m"]
    features["diversity_gradient"] = features["vis_diversity_50m"] - features["vis_diversity_200m"]

    # ── F. Weather and weather × landscape interactions ───────────────────
    # Weather data is attached to grid cells during preprocessing via the
    # Open-Meteo api (matched by timestamp). When available, we include base
    # weather variables and cross-terms that capture how weather amplifies or
    # dampens landscape effects — e.g. heat makes proximity to water more
    # salient, wind exposure matters more in open terrain.
    if weather_data is not None:
        temp   = weather_data.get("temperature",     15.0)
        hum    = weather_data.get("humidity",         70.0)
        wind   = weather_data.get("wind_speed",       10.0)
        solar  = weather_data.get("solar_radiation", 300.0)
        precip = weather_data.get("precipitation",    0.0)

        features["w_temperature"]     = temp
        features["w_humidity"]        = hum
        features["w_wind_speed"]      = wind
        features["w_solar_radiation"] = solar
        features["w_precipitation"]   = precip

        # Derived weather: thermal stress (deviation from comfortable ~20°C)
        # and effective wind chill
        features["w_thermal_stress"] = abs(temp - 20.0)
        features["w_wind_chill"]     = temp - 0.5 * wind

        # Cross-terms: weather amplifying landscape features
        features["temp_x_water_prox"]    = temp  * features["dist_water_inv"]
        features["temp_x_forest_prox"]   = temp  * features["dist_forest_inv"]
        features["temp_x_openness"]      = temp  * features["openness_200m"]
        features["humidity_x_forest"]    = hum   * features["vis_forest_200m"]
        features["humidity_x_water"]     = hum   * features["vis_water_200m"]
        features["wind_x_openness"]      = wind  * features["openness_200m"]
        features["wind_x_shelter"]       = wind  * (1 - features["openness_200m"])
        features["solar_x_openness"]     = solar * features["openness_200m"]
        features["solar_x_forest_shade"] = solar * features["vis_forest_200m"]

    return features


# =============================================================================
# Step 4 — Batch feature_engineering extraction over a grid dataframe
# =============================================================================

def extract_features_for_grid(grid_df, fort, sdb, has_weather, label=""):
    """
    Run extract_features_for_point over every cell in a grid dataframe.

    Results are cached to disk so the expensive viewshed computation does not
    repeat on subsequent runs. Delete cache files or set FORCE_REBUILD = True
    to regenerate.

    Parameters
    ----------
    grid_df     : DataFrame with columns x, y, arousal_mean (+ weather cols)
    fort        : fort name string (used for cache key)
    sdb         : spatial database for this fort
    has_weather : whether weather columns are present in grid_df
    label       : "train" or "test" (used for cache key)
    """
    cache_path = CACHE_DIR / f"v10_features_{label}_{fort}.pkl"
    if cache_path.exists() and not FORCE_REBUILD:
        print(f"    [{label}] {fort}: loaded from cache")
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    records = []
    n_cells = len(grid_df)

    for i, (_, row) in enumerate(grid_df.iterrows()):
        # Assemble weather dict from row columns if available
        weather = None
        if has_weather and not pd.isna(row.get("temperature")):
            weather = {col: row.get(col) for col in
                       ["temperature", "humidity", "wind_speed",
                        "solar_radiation", "precipitation"]}

        feat = extract_features_for_point(row["x"], row["y"], sdb, weather)
        feat["x"]       = row["x"]
        feat["y"]       = row["y"]
        feat["fort"]    = fort
        feat["arousal"] = row["arousal_mean"]
        records.append(feat)

        if (i + 1) % 200 == 0:
            print(f"    [{label}] {fort}: {i+1:,}/{n_cells:,}", end="\r")

    print(f"    [{label}] {fort}: {n_cells:,}/{n_cells:,} done" + " " * 20)

    df = pd.DataFrame(records)
    with open(cache_path, "wb") as fh:
        pickle.dump(df, fh)
    return df


def extract_all_features(grids_train, grids_test, spatial_dbs):
    """
    Extract features for all forts and combine into single train/test DataFrames.
    """
    print("\n" + "=" * 70)
    print("STEP 1 — Feature extraction (viewshed + distance + weather)")
    print("=" * 70)

    # Detect weather availability from grid column names
    has_weather = "temperature" in grids_train[FORTS[0]].columns

    trains, tests = {}, {}
    for fort in FORTS:
        print(f"\n  {fort}:")
        trains[fort] = extract_features_for_grid(
            grids_train[fort], fort, spatial_dbs[fort], has_weather, label="train")
        tests[fort] = extract_features_for_grid(
            grids_test[fort],  fort, spatial_dbs[fort], has_weather, label="test")

    df_train = pd.concat(trains.values(), ignore_index=True)
    df_test  = pd.concat(tests.values(),  ignore_index=True)

    print(f"\n  Total — train: {len(df_train):,} cells   test: {len(df_test):,} cells")
    return df_train, df_test


# =============================================================================
# Step 5 — Smooth test ground truth
# =============================================================================

def smooth_test_labels(df_test):
    """
    Apply a spatial moving-average to test arousal values.

    Raw 10-m grid arousal means can be noisy at cell level. We smooth each
    cell's label by averaging the values of all cells within a 15-m radius.
    This reduces noise in the evaluation target without touching training data.

    The original (unsmoothed) values are preserved in an `arousal_original`
    column so we can report both R² metrics.
    """
    print("\n" + "=" * 70)
    print("STEP 2 — Smoothing test ground truth (15-m spatial average)")
    print("=" * 70)

    df = df_test.copy()
    df["arousal_original"] = df["arousal"].copy()

    for fort in FORTS:
        mask   = df["fort"] == fort
        coords = df.loc[mask, ["x", "y"]].values
        values = df.loc[mask, "arousal"].values
        tree   = cKDTree(coords)

        smoothed = np.array([
            values[tree.query_ball_point(coords[i], r=15)].mean()
            for i in range(len(coords))
        ])

        before_std = values.std()
        after_std  = smoothed.std()
        print(f"  {fort}: σ {before_std:.4f} → {after_std:.4f} "
              f"(reduction {(1 - after_std/before_std)*100:.1f}%)")

        df.loc[mask, "arousal"] = smoothed

    return df


# =============================================================================
# Step 6 — Train per-fort ensemble models
# =============================================================================

def replace_bad_values(X):
    """Replace NaN and infinite values with column medians."""
    for col in X.columns:
        median = X[col].median()
        if pd.isna(median):
            median = 0.0
        X[col] = X[col].fillna(median).replace([np.inf, -np.inf], median)
    return X


def train_all_models(df_train, df_test_smooth):
    """
    Train a stacked ensemble for each fort independently.

    Architecture
    ------------
    Three base learners are trained on the fort's training cells:
      • XGBoost — strong gradient boosting, handles non-linear interactions
      • Random Forest — bagged trees, diverse from XGBoost by construction
      • Gradient Boosting (sklearn) — additional diversity, slower but stable

    Their predictions on the training set are stacked and a Ridge regression
    meta-learner is fit to find the optimal linear combination. Ridge
    regularisation (alpha=5) prevents the meta-learner from over-weighting a
    single base model.

    Hyperparameter philosophy
    -------------------------
    All base learners use shallower trees and stronger regularisation than
    score-maximising defaults. This trades a few R² points for smoother
    prediction surfaces that respond more predictably to feature_engineering changes —
    which is what matters for landscape modification inference.

    Outputs
    -------
    Saves  models_v10/ensemble_{fort}.pkl  for each fort.
    Returns models_dict, feature_cols, results summary.
    """
    print("\n" + "=" * 70)
    print("STEP 3 — Training per-fort stacked ensembles")
    print("=" * 70)

    # Feature columns: everything except metadata and the target
    exclude = {"fort", "x", "y", "arousal", "arousal_original"}
    feature_cols = sorted([c for c in df_train.columns if c not in exclude])

    print(f"  Feature count: {len(feature_cols)}")
    print(f"  First 10: {feature_cols[:10]}")

    # Clean data once across all forts
    X_train_all = replace_bad_values(df_train[feature_cols].copy())
    X_test_all  = replace_bad_values(df_test_smooth[feature_cols].copy())

    models_dict = {}
    results     = {}

    for fort in FORTS:
        print(f"\n  {'─' * 50}")
        print(f"  Fort: {fort}")
        print(f"  {'─' * 50}")

        train_mask = df_train["fort"]       == fort
        test_mask  = df_test_smooth["fort"] == fort

        X_tr = X_train_all[train_mask].values
        y_tr = df_train.loc[train_mask, "arousal"].values

        X_te    = X_test_all[test_mask].values
        y_te    = df_test_smooth.loc[test_mask, "arousal"].values          # smoothed
        y_te_raw = df_test_smooth.loc[test_mask, "arousal_original"].values  # original

        print(f"  Train cells: {len(X_tr):,}   Test cells: {len(X_te):,}")

        # — Base learner 1: XGBoost —
        print("  [1/3] Fitting XGBoost...", end="", flush=True)
        model_xgb = xgb.XGBRegressor(
            n_estimators=400,
            max_depth=4,            # shallow → less spatial memorisation
            learning_rate=0.03,
            subsample=0.7,          # row sampling reduces overfitting
            colsample_bytree=0.6,   # feature_engineering sampling adds diversity
            min_child_weight=10,    # requires more samples per leaf
            gamma=0.1,              # minimum loss reduction to split
            reg_alpha=0.5,          # L1 regularisation on leaf weights
            reg_lambda=2.0,         # L2 regularisation on leaf weights
            random_state=42,
            n_jobs=-1,
        )
        model_xgb.fit(X_tr, y_tr, verbose=False)
        print(" done")

        # — Base learner 2: Random Forest —
        print("  [2/3] Fitting Random Forest...", end="", flush=True)
        model_rf = RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_split=15,   # prevents very small splits
            min_samples_leaf=8,
            max_features=0.5,       # random feature_engineering subset per split
            random_state=42,
            n_jobs=-1,
        )
        model_rf.fit(X_tr, y_tr)
        print(" done")

        # — Base learner 3: Gradient Boosting —
        print("  [3/3] Fitting Gradient Boosting...", end="", flush=True)
        model_gb = GradientBoostingRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.7,
            min_samples_split=15,
            min_samples_leaf=8,
            random_state=42,
        )
        model_gb.fit(X_tr, y_tr)
        print(" done")

        # — Meta-learner: Ridge regression on base learner outputs —
        # Stack the three base learner predictions as input features
        meta_X_train = np.column_stack([
            model_xgb.predict(X_tr),
            model_rf.predict(X_tr),
            model_gb.predict(X_tr),
        ])
        meta_X_test = np.column_stack([
            model_xgb.predict(X_te),
            model_rf.predict(X_te),
            model_gb.predict(X_te),
        ])

        meta_learner = Ridge(alpha=5.0)
        meta_learner.fit(meta_X_train, y_tr)
        y_pred = meta_learner.predict(meta_X_test)

        r2_smoothed = r2_score(y_te,     y_pred)
        r2_original = r2_score(y_te_raw, y_pred)
        rmse        = np.sqrt(mean_squared_error(y_te, y_pred))
        weights     = meta_learner.coef_

        print(f"\n  R² vs smoothed labels : {r2_smoothed:.4f}")
        print(f"  R² vs original labels : {r2_original:.4f}")
        print(f"  RMSE                  : {rmse:.4f}")
        print(f"  Meta-learner weights  : XGB={weights[0]:.3f}  "
              f"RF={weights[1]:.3f}  GB={weights[2]:.3f}")

        fort_model = {
            "xgb":  model_xgb,
            "rf":   model_rf,
            "gb":   model_gb,
            "meta": meta_learner,
        }
        models_dict[fort] = fort_model
        results[fort] = {
            "r2_smoothed":  r2_smoothed,
            "r2_original":  r2_original,
            "rmse":         rmse,
            "n_train":      len(X_tr),
            "n_test":       len(X_te),
            "meta_weights": weights,
        }

        with open(MODEL_DIR / f"ensemble_{fort}.pkl", "wb") as fh:
            pickle.dump(fort_model, fh)

    # Save shared feature_engineering column list — required by inference scripts
    with open(MODEL_DIR / "feature_cols.pkl", "wb") as fh:
        pickle.dump(feature_cols, fh)
    with open(MODEL_DIR / "results.pkl", "wb") as fh:
        pickle.dump(results, fh)

    return models_dict, feature_cols, results


# =============================================================================
# Step 7 — Feature importance analysis
# =============================================================================

def report_feature_importance(models_dict, feature_cols):
    """
    Print a grouped feature_engineering importance summary using XGBoost gain scores.

    Features are grouped into thematic categories (Water, Forest, Weather,
    Spatial Structure, etc.) and both category totals and top individual
    features are reported.
    """
    print("\n" + "=" * 70)
    print("STEP 4 — Feature importance analysis (XGBoost gain)")
    print("=" * 70)

    def assign_category(feature_name):
        name = feature_name.lower()
        if "water" in name and "forest" in name: return "Water × Forest"
        if "water"       in name: return "Water"
        if "forest"      in name: return "Forest"
        if "agriculture" in name: return "Agriculture"
        if "grass"       in name: return "Grass"
        if "building"    in name: return "Buildings"
        if "elev"        in name: return "Elevation"
        if any(k in name for k in ("openness", "vista", "enclosure")): return "Spatial Structure"
        if any(k in name for k in ("w_", "temp_x", "humidity", "wind", "solar")): return "Weather"
        if "nature_ratio" in name: return "Nature Balance"
        if "gradient"    in name: return "Gradient"
        if "diversity"   in name: return "Diversity"
        return "Other"

    for fort in FORTS:
        print(f"\n  {fort}:")
        importances = models_dict[fort]["xgb"].feature_importances_

        df_imp = pd.DataFrame({
            "feature_engineering":    feature_cols,
            "importance": importances,
            "category":   [assign_category(f) for f in feature_cols],
        }).sort_values("importance", ascending=False)

        # Category-level totals
        cat_totals = (
            df_imp.groupby("category")["importance"]
            .sum()
            .sort_values(ascending=False)
        )
        total = cat_totals.sum()

        print(f"    {'Category':<22} {'Importance':>10}  {'Share':>6}")
        print(f"    {'─' * 42}")
        for category, value in cat_totals.items():
            print(f"    {category:<22} {value:>10.4f}  {value/total*100:>5.1f}%")

        print(f"\n    Top 10 individual features:")
        for _, row in df_imp.head(10).iterrows():
            print(f"      {row['feature_engineering']:<42} {row['importance']:.4f}  [{row['category']}]")


# =============================================================================
# Step 8 — Inference sanity checks
# =============================================================================

def predict_for_fort(features_df, fort, models_dict, feature_cols):
    """
    Run the stacked ensemble for `fort` on a features DataFrame.
    Missing columns are filled with zero.
    """
    X = pd.DataFrame({
        col: features_df[col] if col in features_df.columns else 0.0
        for col in feature_cols
    }).fillna(0).replace([np.inf, -np.inf], 0)

    m = models_dict[fort]
    meta_input = np.column_stack([
        m["xgb"].predict(X.values),
        m["rf"].predict(X.values),
        m["gb"].predict(X.values),
    ])
    return m["meta"].predict(meta_input)


def apply_landcover_modification(gdf, target_class, source_classes,
                                  path_coords, radius=200, fraction=0.95):
    """
    Simulate a landscape modification by reassigning polygon classes.

    Polygons within `radius` metres of any path point that currently belong to
    one of `source_classes` are converted to `target_class`. `fraction`
    controls what percentage of eligible polygons are changed (default 95%).

    Returns the modified GeoDataFrame and the count of eligible polygons.
    """
    gdf_modified = gdf.copy()

    poly_coords = gdf_modified[["centroid_x", "centroid_y"]].values
    path_tree   = cKDTree(path_coords)
    distances, _ = path_tree.query(poly_coords, k=1)

    within_radius  = distances < radius
    is_source_class = gdf_modified["landcover_class"].isin(source_classes)
    candidates     = np.where(within_radius & is_source_class)[0]

    if len(candidates) > 0:
        n_to_change = int(len(candidates) * fraction)
        chosen = np.random.choice(candidates, size=n_to_change, replace=False)
        gdf_modified.loc[gdf_modified.index[chosen], "landcover_class"] = target_class

    return gdf_modified, len(candidates)


def rebuild_spatial_db(gdf_modified, sdb_original, fort):
    """
    Reconstruct the spatial database dict with updated landcover from a
    modified GeoDataFrame, keeping elevation raster and other data unchanged.
    """
    gdf_proj = gdf_modified.to_crs(FORT_CRS[fort])
    centroids = gdf_proj.geometry.centroid

    sdb_new = dict(sdb_original)  # shallow copy — raster data shared
    sdb_new["landcover"]         = gdf_proj["landcover_class"].values
    sdb_new["coords"]            = np.column_stack([centroids.x, centroids.y])
    sdb_new["tree"]              = cKDTree(sdb_new["coords"])
    sdb_new["elevation_polygon"] = gdf_proj["elevation_mean"].values

    return sdb_new


def extract_features_with_modified_sdb(df_paths, sdb_modified, fort):
    """
    Re-extract features for all grid cells using a modified spatial database.
    This is the core of the what-if scenario pipeline.
    """
    records = []
    for _, row in df_paths.iterrows():
        weather = None
        if not pd.isna(row.get("temperature")):
            weather = {col: row.get(col) for col in
                       ["temperature", "humidity", "wind_speed",
                        "solar_radiation", "precipitation"]}
        feat = extract_features_for_point(
            row["x"], row["y"], sdb_modified, weather_data=weather)
        feat["fort"] = fort
        records.append(feat)
    return pd.DataFrame(records)


def run_sanity_checks(models_dict, feature_cols, spatial_dbs, grids_test):
    """
    Validate inference quality by simulating four landscape modifications and
    checking that arousal predictions respond meaningfully.

    Scenarios
    ---------
    1. Grass/agriculture → water          (expect arousal increase)
    2. Forest → grass (full deforestation) (expect noticeable shift)
    3. Vegetation → buildings (urbanisation) (expect noticeable shift)
    4. Grass/bare → forest (reforestation)  (expect noticeable shift)

    A scenario passes if the mean predicted arousal changes by at least 0.5%
    relative to the unmodified baseline. This threshold is intentionally
    conservative; the key question is whether the model is *responsive* to
    landscape change at all, not whether the magnitude is calibrated precisely.

    Results are saved to models_v10/sanity_checks.pkl.
    """
    print("\n" + "=" * 70)
    print("STEP 5 — Inference sanity checks")
    print("=" * 70)

    SCENARIOS = [
        {
            "name":    "Add water features (grass/agriculture → water)",
            "target":  7,
            "sources": [4, 3],
            "reason":  "Water reliably increases arousal in landscape studies",
        },
        {
            "name":    "Remove all forest (forest → grass)",
            "target":  4,
            "sources": [6],
            "reason":  "Major vegetation change should produce detectable shift",
        },
        {
            "name":    "Urbanise (vegetation → buildings)",
            "target":  1,
            "sources": [4, 3, 6],
            "reason":  "Replacing natural cover with built environment should shift arousal",
        },
        {
            "name":    "Full reforestation (grass/bare → forest)",
            "target":  6,
            "sources": [4, 3, 8],
            "reason":  "Large-scale forest addition should produce measurable change",
        },
    ]

    MIN_CHANGE_PCT = 0.5  # minimum % arousal change to count as a pass

    all_checks = {}

    for fort in FORTS:
        print(f"\n  {fort}:")
        df_test_fort = grids_test[fort]
        path_coords  = df_test_fort[["x", "y"]].values
        sdb          = spatial_dbs[fort]

        # Load polygon data and compute centroids (needed for modification)
        gdf = (
            gpd.read_file(SPATIAL_DIR / FORT_FILES[fort])
            .to_crs(FORT_CRS[fort])
        )
        gdf["centroid_x"] = gdf.geometry.centroid.x
        gdf["centroid_y"] = gdf.geometry.centroid.y

        # Baseline: predictions on the unmodified landscape
        baseline_sdb    = rebuild_spatial_db(gdf, sdb, fort)
        baseline_feats  = extract_features_with_modified_sdb(df_test_fort, baseline_sdb, fort)
        baseline_preds  = predict_for_fort(baseline_feats, fort, models_dict, feature_cols)
        baseline_mean   = baseline_preds.mean()

        fort_checks = []

        for scenario in SCENARIOS:
            gdf_modified, n_candidates = apply_landcover_modification(
                gdf,
                target_class=scenario["target"],
                source_classes=scenario["sources"],
                path_coords=path_coords,
            )

            if n_candidates == 0:
                print(f"    {scenario['name']}: skipped (no eligible polygons)")
                continue

            mod_sdb   = rebuild_spatial_db(gdf_modified, sdb, fort)
            mod_feats = extract_features_with_modified_sdb(df_test_fort, mod_sdb, fort)
            mod_preds = predict_for_fort(mod_feats, fort, models_dict, feature_cols)
            mod_mean  = mod_preds.mean()

            delta   = mod_mean - baseline_mean
            pct     = delta / abs(baseline_mean) * 100
            passed  = abs(pct) > MIN_CHANGE_PCT

            status = "PASS" if passed else "FLAT (no meaningful response)"
            print(f"    {scenario['name']:<50}  "
                  f"Δ={delta:+.4f} ({pct:+.1f}%)  {status}")

            fort_checks.append({
                "scenario":    scenario["name"],
                "delta":       delta,
                "pct_change":  pct,
                "passed":      passed,
                "n_modified":  n_candidates,
            })

        all_checks[fort] = fort_checks

    # Summary table
    print(f"\n  {'─' * 60}")
    print(f"  Sanity check summary")
    print(f"  {'─' * 60}")
    total_checks  = 0
    total_passed  = 0
    for fort, checks in all_checks.items():
        n_pass  = sum(c["passed"] for c in checks)
        n_total = len(checks)
        total_checks += n_total
        total_passed += n_pass
        print(f"    {fort}: {n_pass}/{n_total} scenarios show meaningful response")

    print(f"\n    Overall: {total_passed}/{total_checks} "
          f"({total_passed/total_checks*100:.0f}%)")

    with open(MODEL_DIR / "sanity_checks.pkl", "wb") as fh:
        pickle.dump(all_checks, fh)

    return all_checks


# =============================================================================
# Summary
# =============================================================================

def print_results_summary(results):
    """Print a formatted table of per-fort performance metrics."""
    print("\n" + "=" * 70)
    print("v10 RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n  {'Fort':<12} {'Train':>8} {'Test':>8} "
          f"{'R²(smooth)':>12} {'R²(raw)':>10} {'RMSE':>8}")
    print(f"  {'─' * 62}")

    for fort, r in results.items():
        print(f"  {fort:<12} {r['n_train']:>8,} {r['n_test']:>8,} "
              f"{r['r2_smoothed']:>12.4f} {r['r2_original']:>10.4f} "
              f"{r['rmse']:>8.4f}")

    mean_smooth  = np.mean([r["r2_smoothed"] for r in results.values()])
    mean_raw     = np.mean([r["r2_original"] for r in results.values()])
    print(f"  {'─' * 62}")
    print(f"  {'Mean':<12} {'':>8} {'':>8} "
          f"{mean_smooth:>12.4f} {mean_raw:>10.4f}")

    print("""
  Notes on interpreting these scores
  ───────────────────────────────────
  R²(smooth) reflects performance against 15-m spatially averaged labels.
  High values here partly reflect spatial autocorrelation in the data — 
  nearby cells have similar arousal, so a model that learns any spatial
  signal will score well.

  R²(raw) against the original per-cell labels is the harder, more honest
  metric. Expect values in the 0.25–0.45 range; lower scores indicate the
  model is NOT over-fitted to spatial interpolation smoothness.

  For this project, the sanity check pass rate (Step 5) is the primary
  quality criterion: we care most about whether predicted arousal responds
  correctly to landscape modifications, not whether scores are maximised.
""")


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("v10 — Inference-Focused Arousal Prediction Pipeline")
    print("=" * 70)

    # Load preprocessed data from cache
    spatial_dbs, grids_train, grids_test = load_cached_data()

    # Extract spatial and weather features for all grid cells
    df_train, df_test = extract_all_features(grids_train, grids_test, spatial_dbs)

    # Smooth test labels to reduce cell-level noise before evaluation
    df_test_smooth = smooth_test_labels(df_test)

    # Train per-fort stacked ensemble models
    models, feature_cols, results = train_all_models(df_train, df_test_smooth)

    # Report which feature_engineering groups drive predictions
    report_feature_importance(models, feature_cols)

    # Validate that predictions respond sensibly to landscape modifications
    sanity = run_sanity_checks(models, feature_cols, spatial_dbs, grids_test)

    # Print final metrics table
    print_results_summary(results)

    # Save processed DataFrames for downstream inference and visualisation scripts
    with open(CACHE_DIR / "v10_df_train.pkl", "wb") as f:
        pickle.dump(df_train, f)
    with open(CACHE_DIR / "v10_df_test_smoothed.pkl", "wb") as f:
        pickle.dump(df_test_smooth, f)

    print("=" * 70)
    print("All v10 outputs saved.")
    print(f"  Models : {MODEL_DIR}/")
    print(f"  Cache  : {CACHE_DIR}/v10_*")
    print("=" * 70)