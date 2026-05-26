"""
pipeline/training/sanity_checks.py — Places & Flows
=====================================================
Validate that predictions respond meaningfully to landscape modifications.

Four scenarios are simulated per fort by reassigning polygon landcover
classes near the visitor path.  A scenario passes if mean predicted
arousal changes by at least MIN_CHANGE_PCT relative to baseline.

This pass rate is the primary quality metric for this project — whether
the model responds correctly to landscape changes matters more than R².
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

from config import TRAIN_FORTS, SPATIAL_DIR, FORT_FILES, FORT_CRS, MODEL_DIR

MIN_CHANGE_PCT = 0.5   # minimum % arousal change to count as a pass

SCENARIOS = [
    {
        "name":    "Add water (grass/agriculture → water)",
        "target":  7,
        "sources": [4, 3],
        "reason":  "Water reliably increases arousal in landscape studies",
    },
    {
        "name":    "Remove forest (forest → grass)",
        "target":  4,
        "sources": [6],
        "reason":  "Major vegetation change should produce detectable shift",
    },
    {
        "name":    "Urbanise (vegetation → buildings)",
        "target":  1,
        "sources": [4, 3, 6],
        "reason":  "Replacing natural cover with built environment shifts arousal",
    },
    {
        "name":    "Reforestation (grass/bare → forest)",
        "target":  6,
        "sources": [4, 3, 8],
        "reason":  "Large-scale forest addition should produce measurable change",
    },
]


def _predict_for_fort(
    features_df: pd.DataFrame,
    fort: str,
    models_dict: dict,
    feature_cols: list,
) -> np.ndarray:
    """Run the stacked ensemble for one fort."""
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


def _apply_modification(
    gdf: gpd.GeoDataFrame,
    target_class: int,
    source_classes: list[int],
    path_coords: np.ndarray,
    radius: float = 200,
    fraction: float = 0.95,
) -> tuple[gpd.GeoDataFrame, int]:
    """
    Simulate a landscape modification by reassigning polygon classes.

    Polygons within ``radius`` m of any path point that belong to
    ``source_classes`` are converted to ``target_class``.
    """
    gdf_mod = gdf.copy()
    poly_coords = gdf_mod[["centroid_x", "centroid_y"]].values
    dists, _    = cKDTree(path_coords).query(poly_coords, k=1)

    within   = dists < radius
    is_src   = gdf_mod["landcover_class"].isin(source_classes)
    cands    = np.where(within & is_src)[0]

    if len(cands) > 0:
        n_change = int(len(cands) * fraction)
        chosen   = np.random.choice(cands, size=n_change, replace=False)
        gdf_mod.loc[gdf_mod.index[chosen], "landcover_class"] = target_class

    return gdf_mod, len(cands)


def _rebuild_sdb(
    gdf_mod: gpd.GeoDataFrame,
    sdb_orig: dict,
    fort: str,
) -> dict:
    """Rebuild spatial DB from a modified GeoDataFrame."""
    gdf_proj  = gdf_mod.to_crs(FORT_CRS[fort])
    centroids = gdf_proj.geometry.centroid
    sdb_new   = dict(sdb_orig)
    sdb_new["landcover"]         = gdf_proj["landcover_class"].values
    sdb_new["coords"]            = np.column_stack([centroids.x, centroids.y])
    sdb_new["tree"]              = cKDTree(sdb_new["coords"])
    sdb_new["elevation_polygon"] = gdf_proj["elevation_mean"].values
    return sdb_new


def _extract_for_sdb(
    df_paths: pd.DataFrame,
    sdb: dict,
    fort: str,
) -> pd.DataFrame:
    """Re-extract features for all grid cells using a modified SDB."""
    from training.feature_extraction import extract_features_for_point

    records = []
    for _, row in df_paths.iterrows():
        weather = None
        if not pd.isna(row.get("temperature")):
            weather = {c: row.get(c) for c in
                       ["temperature", "humidity", "wind_speed",
                        "precipitation", "hour_sin", "hour_cos"]}
        feat         = extract_features_for_point(row["x"], row["y"], sdb, weather)
        feat["fort"] = fort
        records.append(feat)
    return pd.DataFrame(records)


def run_sanity_checks(
    models_dict: dict,
    feature_cols: list,
    spatial_dbs: dict,
    grids_test: dict,
) -> dict:
    """
    Run four landscape modification scenarios per fort and report pass rate.

    Results are saved to models/sanity_checks.pkl.

    Parameters
    ----------
    models_dict : dict
    feature_cols : list[str]
    spatial_dbs : dict
    grids_test : dict
        {fort: DataFrame of test grid cells}

    Returns
    -------
    dict
        {fort: list of scenario result dicts}
    """
    print("\n" + "=" * 70)
    print("STEP 5 — Inference sanity checks")
    print("=" * 70)

    all_checks: dict = {}

    for fort in TRAIN_FORTS:
        print(f"\n  {fort}:")
        df_test     = grids_test[fort]
        path_coords = df_test[["x", "y"]].values
        sdb         = spatial_dbs[fort]

        gdf = gpd.read_file(SPATIAL_DIR / FORT_FILES[fort]).to_crs(FORT_CRS[fort])
        gdf["centroid_x"] = gdf.geometry.centroid.x
        gdf["centroid_y"] = gdf.geometry.centroid.y

        # Baseline
        base_sdb   = _rebuild_sdb(gdf, sdb, fort)
        base_feats = _extract_for_sdb(df_test, base_sdb, fort)
        base_preds = _predict_for_fort(base_feats, fort, models_dict, feature_cols)
        base_mean  = base_preds.mean()

        fort_checks = []
        for scenario in SCENARIOS:
            gdf_mod, n_cands = _apply_modification(
                gdf, scenario["target"], scenario["sources"], path_coords,
            )
            if n_cands == 0:
                print(f"    {scenario['name']}: skipped (no eligible polygons)")
                continue

            mod_sdb   = _rebuild_sdb(gdf_mod, sdb, fort)
            mod_feats = _extract_for_sdb(df_test, mod_sdb, fort)
            mod_preds = _predict_for_fort(mod_feats, fort, models_dict, feature_cols)
            mod_mean  = mod_preds.mean()

            delta  = mod_mean - base_mean
            pct    = delta / abs(base_mean) * 100
            passed = abs(pct) > MIN_CHANGE_PCT
            status = "PASS" if passed else "FLAT"
            print(f"    {scenario['name']:<52}  "
                  f"Δ={delta:+.4f} ({pct:+.1f}%)  {status}")

            fort_checks.append({
                "scenario":   scenario["name"],
                "delta":      delta,
                "pct_change": pct,
                "passed":     passed,
                "n_modified": n_cands,
            })

        all_checks[fort] = fort_checks

    # Summary
    total  = sum(len(v) for v in all_checks.values())
    passed = sum(c["passed"] for v in all_checks.values() for c in v)
    print(f"\n  Overall: {passed}/{total} ({passed/total*100:.0f}%) scenarios pass")

    with open(MODEL_DIR / "sanity_checks.pkl", "wb") as fh:
        pickle.dump(all_checks, fh)

    return all_checks