"""
pipeline/training/feature_extraction.py — Places & Flows
==========================================================
Feature extraction for training grid cells, including literature-informed
feature weighting via amplified feature copies.

Feature weighting rationale
----------------------------
Tree-based models (XGBoost, RF) are largely scale-invariant — they find
split thresholds rather than operating on magnitudes.  To encode domain
knowledge priors we create *amplified copies* of important feature columns.
This increases the probability that the tree algorithm selects those
features for splitting.

Weights are defined in config.FEATURE_WEIGHTS and applied at the end of
``extract_features_for_grid``.  They are transparent and easy to adjust.

See config.py for full theoretical justification of each weight group.

Solar radiation exclusion
--------------------------
``solar_radiation`` is NOT included in the feature set.  It is a proxy
for time-of-day rather than genuine landscape light exposure and introduces
a confound with visitor behaviour patterns.  Time-of-day is captured
instead via ``hour_sin`` / ``hour_cos`` circular encoding.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

from config import CACHE_DIR, FORCE_REBUILD, FEATURE_WEIGHTS
from training.viewshed import get_elevation_at, compute_line_of_sight


def extract_features_for_point(
    x: float,
    y: float,
    sdb: dict,
    weather_data: dict = None,
) -> dict:
    """
    Compute the full feature vector for one map location.

    Feature groups
    --------------
    A. Observer landcover  — one-hot flags for the polygon underfoot
    B. Relative elevation  — topographic position within local context
    C. Distance to classes — nearest polygon of each landcover type
    D. Viewshed content    — fraction of each class visible at 50/100/200 m
                             after line-of-sight filtering
    E. Composition indices — enclosure, vista, water prominence, etc.
    F. Weather + time-of-day — base variables and landscape cross-terms
                               (solar_radiation excluded)

    Parameters
    ----------
    x, y : float
        Grid cell projected coordinates.
    sdb : dict
        Spatial database for this fort.
    weather_data : dict, optional
        Keys: temperature, humidity, wind_speed, precipitation,
        hour_sin, hour_cos.  solar_radiation is ignored even if present.

    Returns
    -------
    dict
        Feature name → float value.
    """
    point    = np.array([[x, y]])
    features = {}

    # ── A. Observer landcover ──────────────────────────────────────────
    _, nearest_idx = sdb["tree"].query(point, k=1)
    obs_lc         = sdb["landcover"][nearest_idx[0]]
    obs_elev       = get_elevation_at(x, y, sdb)

    for code, name in [(1, "buildings"), (2, "roads"),  (3, "agriculture"),
                       (4, "grass"),     (6, "forest"), (7, "water"), (8, "bare")]:
        features[f"lc_{name}"] = float(obs_lc == code)

    # ── B. Relative elevation ──────────────────────────────────────────
    _, nbr_idx = sdb["tree"].query(point, k=min(21, len(sdb["coords"])))
    nbr_elevs  = np.array([
        get_elevation_at(*sdb["coords"][i], sdb) for i in nbr_idx[0][1:]
    ])
    local_min   = nbr_elevs.min()
    local_max   = nbr_elevs.max()
    local_range = local_max - local_min

    features["elev_above_local_mean"] = obs_elev - nbr_elevs.mean()
    features["elev_above_local_min"]  = obs_elev - local_min
    features["local_elev_range"]      = local_range
    features["local_elev_std"]        = nbr_elevs.std()
    features["elev_position_norm"]    = (obs_elev - local_min) / (local_range + 0.01)

    # ── C. Distance to each landcover type ────────────────────────────
    for lc_code, lc_name in [(7, "water"), (6, "forest"),   (1, "buildings"),
                              (4, "grass"), (3, "agriculture"), (2, "roads")]:
        mask = sdb["landcover"] == lc_code
        if mask.any():
            d, _ = cKDTree(sdb["coords"][mask]).query(point, k=1)
            dist = float(d[0])
        else:
            dist = 1000.0
        features[f"dist_{lc_name}"]     = dist
        features[f"dist_{lc_name}_inv"] = 1.0 / (dist + 1.0)
        features[f"dist_{lc_name}_log"] = np.log1p(dist)

    # ── D. Viewshed content at multiple radii ─────────────────────────
    for radius in [50, 100, 200]:
        cand_idx    = sdb["tree"].query_ball_point(point, r=radius)[0]
        if len(cand_idx) <= 1:
            for lc_name in ["water","forest","grass","buildings","agriculture","bare"]:
                features[f"vis_{lc_name}_{radius}m"] = 0.0
            features[f"vis_elev_range_{radius}m"] = 0.0
            features[f"vis_diversity_{radius}m"]  = 0.0
            features[f"openness_{radius}m"]       = 1.0
            continue

        cand_coords = sdb["coords"][cand_idx]
        cand_elevs  = np.array([
            get_elevation_at(*sdb["coords"][ci], sdb) for ci in cand_idx
        ])
        cand_lc     = sdb["landcover"][cand_idx]
        n_los       = 3 if radius <= 100 else 5
        vis_mask    = compute_line_of_sight(
            x, y, obs_elev, cand_coords, cand_elevs, sdb,
            eye_height=1.7, n_samples=n_los,
        )

        n_vis   = vis_mask.sum()
        n_total = len(cand_idx)

        if n_vis > 0:
            vis_lc   = cand_lc[vis_mask]
            vis_elev = cand_elevs[vis_mask]
            features[f"vis_water_{radius}m"]       = (vis_lc == 7).sum() / n_vis
            features[f"vis_forest_{radius}m"]      = (vis_lc == 6).sum() / n_vis
            features[f"vis_grass_{radius}m"]       = (vis_lc == 4).sum() / n_vis
            features[f"vis_buildings_{radius}m"]   = (vis_lc == 1).sum() / n_vis
            features[f"vis_agriculture_{radius}m"] = (vis_lc == 3).sum() / n_vis
            features[f"vis_bare_{radius}m"]        = (vis_lc == 8).sum() / n_vis
            features[f"vis_elev_range_{radius}m"]  = vis_elev.max() - vis_elev.min()
            features[f"vis_diversity_{radius}m"]   = float(len(np.unique(vis_lc)))
            features[f"openness_{radius}m"]        = n_vis / n_total
        else:
            for lc_name in ["water","forest","grass","buildings","agriculture","bare"]:
                features[f"vis_{lc_name}_{radius}m"] = 0.0
            features[f"vis_elev_range_{radius}m"] = 0.0
            features[f"vis_diversity_{radius}m"]  = 0.0
            features[f"openness_{radius}m"]       = 0.0

    # ── E. Composition and interaction indices ────────────────────────
    for r in [50, 100, 200]:
        w  = features[f"vis_water_{r}m"]
        fo = features[f"vis_forest_{r}m"]
        g  = features[f"vis_grass_{r}m"]
        b  = features[f"vis_buildings_{r}m"]
        ba = features[f"vis_bare_{r}m"]
        op = features[f"openness_{r}m"]
        div = features[f"vis_diversity_{r}m"]
        er  = features[f"vis_elev_range_{r}m"]
        nat = w + fo + g
        blt = b + ba

        features[f"water_x_forest_{r}m"]   = w * fo
        features[f"enclosure_{r}m"]        = (1 - op) * div
        features[f"vista_{r}m"]            = op * features["elev_above_local_mean"] * er
        features[f"water_prominence_{r}m"] = w * features["dist_water_inv"]
        features[f"forest_immersion_{r}m"] = fo * (1 - op)
        features[f"nature_ratio_{r}m"]     = nat / (nat + blt + 0.01)

    for lc_name in ["water", "forest", "grass"]:
        features[f"{lc_name}_gradient"] = (
            features[f"vis_{lc_name}_50m"] - features[f"vis_{lc_name}_200m"]
        )
    features["openness_gradient"]  = features["openness_50m"]  - features["openness_200m"]
    features["diversity_gradient"] = features["vis_diversity_50m"] - features["vis_diversity_200m"]

    # ── F. Weather + time-of-day (solar_radiation excluded) ───────────
    if weather_data is not None:
        temp   = weather_data.get("temperature",  15.0)
        hum    = weather_data.get("humidity",      70.0)
        wind   = weather_data.get("wind_speed",    10.0)
        precip = weather_data.get("precipitation",  0.0)
        h_sin  = weather_data.get("hour_sin",       0.0)
        h_cos  = weather_data.get("hour_cos",       1.0)

        # Explicitly skip solar_radiation even if present in weather_data
        features["w_temperature"]  = temp
        features["w_humidity"]     = hum
        features["w_wind_speed"]   = wind
        features["w_precipitation"] = precip
        features["hour_sin"]        = h_sin
        features["hour_cos"]        = h_cos
        features["w_thermal_stress"] = abs(temp - 20.0)
        features["w_wind_chill"]     = temp - 0.5 * wind

        features["temp_x_water_prox"]    = temp * features["dist_water_inv"]
        features["temp_x_forest_prox"]   = temp * features["dist_forest_inv"]
        features["temp_x_openness"]      = temp * features["openness_200m"]
        features["humidity_x_forest"]    = hum  * features["vis_forest_200m"]
        features["humidity_x_water"]     = hum  * features["vis_water_200m"]
        features["wind_x_openness"]      = wind * features["openness_200m"]
        features["wind_x_shelter"]       = wind * (1 - features["openness_200m"])
        features["w_precip_x_openness"]  = precip * features["openness_200m"]

    return features


def _apply_feature_weights(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create amplified copies of features matching each weight pattern.

    For each (pattern, weight) in FEATURE_WEIGHTS, any column whose name
    contains the pattern gets a new column suffixed ``_w`` with values
    multiplied by the weight.  This is the mechanism by which domain-knowledge
    priors are encoded without modifying the base feature values.

    The amplified columns are included alongside the originals so the
    model can use both.

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame output of ``extract_features_for_grid``.

    Returns
    -------
    pd.DataFrame
        Original columns + amplified copies.
    """
    new_cols = {}
    for pattern, weight in FEATURE_WEIGHTS.items():
        if weight == 1.0:
            continue
        matching = [c for c in df.columns if pattern in c and not c.endswith("_w")]
        for col in matching:
            new_cols[f"{col}_w"] = df[col] * weight

    if new_cols:
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df


def extract_features_for_grid(
    grid_df: pd.DataFrame,
    fort: str,
    sdb: dict,
    has_weather: bool,
    label: str = "",
) -> pd.DataFrame:
    """
    Extract features for every cell in grid_df, cache, and apply weights.

    Parameters
    ----------
    grid_df : pd.DataFrame
        Grid cells with x, y, arousal_mean, fort [, weather cols].
    fort : str
    sdb : dict
    has_weather : bool
    label : str
        "train" or "test" — used for cache key.

    Returns
    -------
    pd.DataFrame
        Feature DataFrame with original + weighted amplified columns.
    """
    cache_path = CACHE_DIR / f"v10_features_{label}_{fort}.pkl"
    if cache_path.exists() and not FORCE_REBUILD:
        print(f"    [{label}] {fort}: loaded from cache")
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    records = []
    n_cells = len(grid_df)
    tod_cols = ["hour_sin", "hour_cos"]

    for i, (_, row) in enumerate(grid_df.iterrows()):
        weather = None
        if has_weather and not pd.isna(row.get("temperature")):
            weather = {
                c: row.get(c) for c in
                ["temperature", "humidity", "wind_speed", "precipitation"]
                + tod_cols
            }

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
    df = _apply_feature_weights(df)

    with open(cache_path, "wb") as fh:
        pickle.dump(df, fh)

    return df


def extract_all_features(
    grids_train: dict,
    grids_test: dict,
    spatial_dbs: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract features for all forts and combine into single DataFrames.

    Returns
    -------
    df_train, df_test : pd.DataFrame
    """
    from config import TRAIN_FORTS

    print("\n" + "=" * 70)
    print("STEP 1 — Feature extraction (viewshed + distance + weather + weights)")
    print("=" * 70)

    has_weather = "temperature" in grids_train[TRAIN_FORTS[0]].columns

    trains, tests = {}, {}
    for fort in TRAIN_FORTS:
        print(f"\n  {fort}:")
        trains[fort] = extract_features_for_grid(
            grids_train[fort], fort, spatial_dbs[fort], has_weather, label="train")
        tests[fort] = extract_features_for_grid(
            grids_test[fort],  fort, spatial_dbs[fort], has_weather, label="test")

    df_train = pd.concat(trains.values(), ignore_index=True)
    df_test  = pd.concat(tests.values(),  ignore_index=True)

    print(f"\n  Total — train: {len(df_train):,}   test: {len(df_test):,}")
    print(f"  Features: {len([c for c in df_train.columns if c not in {'fort','x','y','arousal'}])}")
    return df_train, df_test