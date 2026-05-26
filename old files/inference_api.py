"""
inference_api.py — Places & Flows
===================================
api boundary between the UI layer and the inference/feature_engineering
logic that lives in the model-training and feature_engineering modules.

Design rationale
----------------
The UI never calls feature extraction or model prediction directly.
Instead it calls functions here and gets back a plain ``np.ndarray``
of predictions.  This means:

* Swapping out the inference backend (different model, REST api, etc.)
  requires changing this file only — the UI is untouched.
* ``InferenceWorker`` (the QThread) lives here because it is the
  *mechanism* of calling inference asynchronously, not a UI concern.
* The feature_engineering imports are isolated: if those modules change
  their function signatures, only this file adapts.

What this file does NOT do
--------------------------
* It does not render anything.
* It does not own application state (boxes, current fort, etc.).
* It does not know about PyQt6 widgets — only QThread / pyqtSignal,
  which are pure threading primitives.
"""

import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
from shapely.geometry import Point  # used in elevation fallback
from PyQt6.QtCore import QThread, pyqtSignal

from config import (
    EXPERIENCE_RADIUS, VISUAL_RADIUS, EYE_HEIGHT,
    LOS_SAMPLES, VIEWSHED_R_INFER,
)

warnings.filterwarnings("ignore")

try:
    import rasterio
    from rasterio.transform import rowcol
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


# ---------------------------------------------------------------------------
# Elevation helpers
# ---------------------------------------------------------------------------

def elevation_at(x: float, y: float, sdb: dict) -> float:
    """
    Return the terrain elevation at (x, y).

    Prefers raster lookup (sub-metre accuracy) and falls back to
    polygon centroid KNN when raster data is unavailable.

    Parameters
    ----------
    x, y : float
        Projected coordinates in the fort's native CRS.
    sdb : dict
        Spatial database for the current fort.
    """
    if sdb.get("elevation_raster") is not None:
        try:
            r, c = rowcol(sdb["elevation_transform"], x, y)
            shape = sdb["elevation_raster"].shape
            if 0 <= r < shape[0] and 0 <= c < shape[1]:
                v = float(sdb["elevation_raster"][r, c])
                if not np.isnan(v):
                    return v
        except Exception:
            pass
    _, idx = sdb["tree"].query([[x, y]], k=1)
    return float(sdb["elevation_polygon"][idx[0]])


# ---------------------------------------------------------------------------
# Viewshed
# ---------------------------------------------------------------------------

def hybrid_viewshed(obs_x: float, obs_y: float, obs_elev: float, sdb: dict) -> dict:
    """
    Compute a hybrid viewshed from an observer position.

    Within ``EXPERIENCE_RADIUS`` all cells are considered visible
    (experiential zone — the visitor is immersed regardless of sightlines).
    Beyond that radius, a line-of-sight ray is cast at ``LOS_SAMPLES``
    intermediate points up to ``VISUAL_RADIUS``.

    Parameters
    ----------
    obs_x, obs_y : float
        Observer position in projected coordinates.
    obs_elev : float
        Ground elevation at observer position (m).
    sdb : dict
        Spatial database for the current fort.

    Returns
    -------
    dict
        Keyed by radius (50, 100, 200).  Each value contains:
        ``visible_idx``, ``n_candidates``, ``n_visible``.
    """
    pt    = np.array([[obs_x, obs_y]])
    obs_z = obs_elev + EYE_HEIGHT

    all_idx = np.array(sdb["tree"].query_ball_point(pt, r=VISUAL_RADIUS)[0])
    if len(all_idx) == 0:
        return {r: {"visible_idx": np.array([], dtype=int),
                    "n_candidates": 0, "n_visible": 0}
                for r in [50, 100, 200]}

    all_coords = sdb["coords"][all_idx]
    all_dists  = np.sqrt(
        (all_coords[:, 0] - obs_x) ** 2 + (all_coords[:, 1] - obs_y) ** 2
    )

    exp_mask = all_dists <= EXPERIENCE_RADIUS
    los_vis  = np.zeros(len(all_idx), dtype=bool)

    for i in np.where(all_dists > EXPERIENCE_RADIUS)[0]:
        tx, ty = all_coords[i]
        d      = all_dists[i]
        if d < 5:
            los_vis[i] = True
            continue
        tz      = elevation_at(tx, ty, sdb)
        blocked = False
        for frac in np.linspace(0.15, 0.85, LOS_SAMPLES):
            sx = obs_x + frac * (tx - obs_x)
            sy = obs_y + frac * (ty - obs_y)
            se = elevation_at(sx, sy, sdb)
            sl = obs_z + frac * (tz - obs_z)
            if se > sl:
                blocked = True
                break
        los_vis[i] = not blocked

    full_vis = exp_mask | los_vis
    results  = {}
    for radius in [50, 100, 200]:
        rm = all_dists <= radius
        rv = rm & full_vis
        results[radius] = {
            "visible_idx": all_idx[rv],
            "n_candidates": int(rm.sum()),
            "n_visible":    int(rv.sum()),
        }
    return results


# ---------------------------------------------------------------------------
# Feature extraction  (single point)
# ---------------------------------------------------------------------------

def extract_features(x: float, y: float, sdb: dict, weather_data: dict = None) -> dict:
    """
    Extract all ~96 spatial and viewshed features for a single grid point.

    Features include:
    - Local landcover one-hot encoding
    - Elevation context (above mean/min, range, std, normalised position)
    - Distance to each landcover class (raw, inverse, log)
    - Viewshed composition at 50 / 100 / 200 m (fraction per class,
      elevation range, diversity, openness)
    - Composite indices (enclosure, vista, water prominence, etc.)
    - Gradient features (50 m vs 200 m deltas)
    - Optional weather × spatial interaction features

    Parameters
    ----------
    x, y : float
        Grid point projected coordinates.
    sdb : dict
        Spatial database for the current fort.
    weather_data : dict, optional
        Keys: ``temperature``, ``humidity``, ``wind_speed``,
        ``solar_radiation``, ``precipitation``.

    Returns
    -------
    dict
        Feature name → float value.
    """
    pt = np.array([[x, y]])
    f  = {}

    _, idx_n = sdb["tree"].query(pt, k=1)
    obs_lc   = sdb["landcover"][idx_n[0]]
    obs_elev = elevation_at(x, y, sdb)

    # Local landcover one-hot
    for code, name in [(1, "buildings"), (2, "roads"), (3, "agriculture"),
                       (4, "grass"), (6, "forest"), (7, "water"), (8, "bare")]:
        f[f"lc_{name}"] = float(obs_lc == code)

    # Local elevation context
    _, nbr_i = sdb["tree"].query(pt, k=min(21, len(sdb["coords"])))
    nbr_e    = np.array([elevation_at(*sdb["coords"][i], sdb) for i in nbr_i[0][1:]])
    if len(nbr_e) > 0:
        f["elev_above_local_mean"] = obs_elev - nbr_e.mean()
        f["elev_above_local_min"]  = obs_elev - nbr_e.min()
        f["local_elev_range"]      = nbr_e.max() - nbr_e.min()
        f["local_elev_std"]        = nbr_e.std()
        f["elev_position_norm"]    = (
            (obs_elev - nbr_e.min()) / (nbr_e.max() - nbr_e.min() + 0.01)
        )
    else:
        for k in ["elev_above_local_mean", "elev_above_local_min",
                  "local_elev_range", "local_elev_std"]:
            f[k] = 0.0
        f["elev_position_norm"] = 0.5

    # Distance features per landcover class
    for lc_code, lc_name in [(7, "water"), (6, "forest"), (1, "buildings"),
                              (4, "grass"), (3, "agriculture"), (2, "roads")]:
        mask = sdb["landcover"] == lc_code
        if mask.any():
            d, _ = cKDTree(sdb["coords"][mask]).query(pt, k=1)
            f[f"dist_{lc_name}"]     = float(d[0])
            f[f"dist_{lc_name}_inv"] = 1.0 / (float(d[0]) + 1)
            f[f"dist_{lc_name}_log"] = float(np.log1p(d[0]))
        else:
            f[f"dist_{lc_name}"]     = 1000.0
            f[f"dist_{lc_name}_inv"] = 0.001
            f[f"dist_{lc_name}_log"] = float(np.log1p(1000))

    # Viewshed features
    vs = hybrid_viewshed(x, y, obs_elev, sdb)
    for radius in [50, 100, 200]:
        vsr = vs[radius]
        if vsr["n_visible"] > 0:
            vi   = vsr["visible_idx"]
            vlc  = sdb["landcover"][vi]
            vele = np.array([elevation_at(*sdb["coords"][i], sdb) for i in vi])
            n    = len(vi)
            nc   = vsr["n_candidates"]
            f[f"vis_water_{radius}m"]       = float((vlc == 7).sum() / n)
            f[f"vis_forest_{radius}m"]      = float((vlc == 6).sum() / n)
            f[f"vis_grass_{radius}m"]       = float((vlc == 4).sum() / n)
            f[f"vis_buildings_{radius}m"]   = float((vlc == 1).sum() / n)
            f[f"vis_agriculture_{radius}m"] = float((vlc == 3).sum() / n)
            f[f"vis_bare_{radius}m"]        = float((vlc == 8).sum() / n)
            f[f"vis_elev_range_{radius}m"]  = float(vele.max() - vele.min())
            f[f"vis_diversity_{radius}m"]   = float(len(np.unique(vlc)))
            f[f"openness_{radius}m"]        = float(n / max(nc, 1))
        else:
            for k in ["water", "forest", "grass", "buildings", "agriculture", "bare"]:
                f[f"vis_{k}_{radius}m"] = 0.0
            f[f"vis_elev_range_{radius}m"] = 0.0
            f[f"vis_diversity_{radius}m"]  = 0.0
            f[f"openness_{radius}m"]       = 0.0

    # Composite features
    for r in [50, 100, 200]:
        nat = f[f"vis_water_{r}m"] + f[f"vis_forest_{r}m"] + f[f"vis_grass_{r}m"]
        blt = f[f"vis_buildings_{r}m"] + f[f"vis_bare_{r}m"]
        f[f"water_x_forest_{r}m"]   = f[f"vis_water_{r}m"] * f[f"vis_forest_{r}m"]
        f[f"enclosure_{r}m"]        = (1 - f[f"openness_{r}m"]) * f[f"vis_diversity_{r}m"]
        f[f"vista_{r}m"]            = (f[f"openness_{r}m"]
                                       * f["elev_above_local_mean"]
                                       * f[f"vis_elev_range_{r}m"])
        f[f"water_prominence_{r}m"] = f[f"vis_water_{r}m"] * f["dist_water_inv"]
        f[f"forest_immersion_{r}m"] = f[f"vis_forest_{r}m"] * (1 - f[f"openness_{r}m"])
        f[f"nature_ratio_{r}m"]     = nat / (nat + blt + 0.01)

    # Gradient features
    for k in ["water", "forest", "grass"]:
        f[f"{k}_gradient"] = f[f"vis_{k}_50m"] - f[f"vis_{k}_200m"]
    f["openness_gradient"]  = f["openness_50m"]      - f["openness_200m"]
    f["diversity_gradient"] = f["vis_diversity_50m"] - f["vis_diversity_200m"]

    # Optional weather × spatial interaction features
    if weather_data is not None:
        temp  = weather_data.get("temperature",     15)
        hum   = weather_data.get("humidity",        70)
        wind  = weather_data.get("wind_speed",      10)
        solar = weather_data.get("solar_radiation", 300)
        f["w_temperature"]        = temp
        f["w_humidity"]           = hum
        f["w_wind_speed"]         = wind
        f["w_solar_radiation"]    = solar
        f["w_precipitation"]      = weather_data.get("precipitation", 0)
        f["w_thermal_stress"]     = abs(temp - 20)
        f["w_wind_chill"]         = temp - 0.5 * wind
        f["temp_x_water_prox"]    = temp  * f["dist_water_inv"]
        f["temp_x_forest_prox"]   = temp  * f["dist_forest_inv"]
        f["temp_x_openness"]      = temp  * f["openness_200m"]
        f["humidity_x_forest"]    = hum   * f["vis_forest_200m"]
        f["humidity_x_water"]     = hum   * f["vis_water_200m"]
        f["wind_x_openness"]      = wind  * f["openness_200m"]
        f["wind_x_shelter"]       = wind  * (1 - f["openness_200m"])
        f["solar_x_openness"]     = solar * f["openness_200m"]
        f["solar_x_forest_shade"] = solar * f["vis_forest_200m"]

    return f


# ---------------------------------------------------------------------------
# Batch feature extraction
# ---------------------------------------------------------------------------

def extract_batch(df_grid: pd.DataFrame, sdb: dict) -> pd.DataFrame:
    """
    Extract features for every row in *df_grid*.

    Parameters
    ----------
    df_grid : pd.DataFrame
        Must contain ``x``, ``y``, ``fort`` columns. Optionally
        contains weather columns (``temperature``, ``humidity``, etc.).
    sdb : dict
        Spatial database for the current fort.

    Returns
    -------
    pd.DataFrame
        One row per input point, one column per feature.
    """
    has_weather = "temperature" in df_grid.columns
    records     = []
    for _, row in df_grid.iterrows():
        wd = None
        if has_weather:
            t = row.get("temperature")
            if t is not None and not pd.isna(t):
                wd = {c: row.get(c) for c in
                      ["temperature", "humidity", "wind_speed",
                       "solar_radiation", "precipitation"]}
        feat         = extract_features(row["x"], row["y"], sdb, weather_data=wd)
        feat["fort"] = row["fort"]
        records.append(feat)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def run_predict(feats_df: pd.DataFrame, models: dict, fcols: list) -> np.ndarray:
    """
    Run the stacked ensemble and return phasic-Z predictions.

    The three base learners (XGBoost, RF, GradientBoosting) each
    produce a prediction column; those are stacked and fed to the
    Ridge meta-learner.

    Parameters
    ----------
    feats_df : pd.DataFrame
        Feature DataFrame (output of ``extract_batch``).
    models : dict
        Keys ``"xgb"``, ``"rf"``, ``"gb"``, ``"meta"``.
    fcols : list[str]
        Ordered feature column list from training.

    Returns
    -------
    np.ndarray
        1-D array of predicted phasic-Z scores, one per input row.
    """
    X = pd.DataFrame(
        {c: feats_df[c] if c in feats_df.columns else 0.0 for c in fcols}
    )
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    meta_input = np.column_stack([
        models["xgb"].predict(X.values),
        models["rf"].predict(X.values),
        models["gb"].predict(X.values),
    ])
    return models["meta"].predict(meta_input)


# ---------------------------------------------------------------------------
# Geometry overlay helpers
# ---------------------------------------------------------------------------

def apply_overlay(
    gdf_base: gpd.GeoDataFrame,
    edits: list[dict],
    fort_crs: str,
) -> gpd.GeoDataFrame:
    """
    Apply a list of painted edits to the base GeoDataFrame.

    Each edit is a dict with keys:

    * ``"geometry"``        — a Shapely geometry (Point/LineString buffer)
      built by the UI on mouse-release.
    * ``"landcover_class"`` — integer landcover code to assign inside the
      geometry.
    * ``"elev_offset"``     — optional float elevation delta (default 0).

    For each edit the function splits every intersecting polygon into an
    *inside* fragment (new class / elevation) and an *outside* fragment
    (unchanged).  Slivers below 0.1 m² are discarded.

    Parameters
    ----------
    gdf_base : gpd.GeoDataFrame
        Original fort landcover layer.
    edits : list of dict
        Painted edits produced by the UI.
    fort_crs : str
        CRS string (kept for api compatibility).

    Returns
    -------
    gpd.GeoDataFrame
        New GeoDataFrame with split polygons and updated attributes.
    """
    gdf = gdf_base.copy()

    for edit in edits:
        stroke_geom     = edit["geometry"]
        lc_code         = edit["landcover_class"]
        elev_offset     = edit.get("elev_offset", 0)
        intersects_mask = gdf.geometry.intersects(stroke_geom)
        if not intersects_mask.any():
            continue

        new_rows = []
        drop_idx = []

        for idx in gdf[intersects_mask].index:
            orig_geom = gdf.loc[idx, "geometry"]
            orig_elev = gdf.loc[idx, "elevation_mean"]
            inside    = orig_geom.intersection(stroke_geom)
            outside   = orig_geom.difference(stroke_geom)
            drop_idx.append(idx)

            if not inside.is_empty and inside.area > 0.1:
                row_in = gdf.loc[idx].copy()
                row_in["geometry"]        = inside
                row_in["landcover_class"] = lc_code
                row_in["elevation_mean"]  = orig_elev + elev_offset
                new_rows.append(row_in)

            if not outside.is_empty and outside.area > 0.1:
                row_out = gdf.loc[idx].copy()
                row_out["geometry"] = outside
                new_rows.append(row_out)

        gdf = gdf.drop(index=drop_idx)
        if new_rows:
            gdf = pd.concat(
                [gdf, gpd.GeoDataFrame(new_rows, crs=gdf.crs)],
                ignore_index=True,
            )

    gdf["centroid_x"] = gdf.geometry.centroid.x
    gdf["centroid_y"] = gdf.geometry.centroid.y
    return gdf


def build_spatial_db(gdf: gpd.GeoDataFrame, sdb_base: dict) -> dict:
    """
    Rebuild spatial database arrays and KD-tree from a (modified) GeoDataFrame.

    Only the arrays that change with landcover/elevation edits are
    rebuilt; raster arrays from ``sdb_base`` are carried over unchanged.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Modified fort landcover layer (output of ``apply_overlay``).
    sdb_base : dict
        Original spatial database to copy static fields from.

    Returns
    -------
    dict
        Updated spatial database ready for feature extraction.
    """
    sdb = dict(sdb_base)
    sdb["landcover"]         = gdf["landcover_class"].values
    sdb["elevation_polygon"] = gdf["elevation_mean"].values
    cx = gdf["centroid_x"].values
    cy = gdf["centroid_y"].values
    sdb["coords"] = np.column_stack([cx, cy])
    sdb["tree"]   = cKDTree(sdb["coords"])
    return sdb


# ---------------------------------------------------------------------------
# Async inference worker (QThread)
# ---------------------------------------------------------------------------

class InferenceWorker(QThread):
    """
    Background QThread that runs feature extraction and prediction
    without blocking the UI event loop.

    Only cells whose viewshed overlaps a modification box are
    recomputed; unchanged cells keep their baseline prediction.
    This is the primary source of the per-peer speed improvement.

    Signals
    -------
    finished : np.ndarray
        Emitted with the full updated prediction array when done.
    progress : str
        Emitted with a status string during computation.

    Parameters
    ----------
    df_paths : pd.DataFrame
        All path grid points for the current fort.
    sdb_mod : dict
        Spatial database rebuilt after applying overlay boxes.
    baseline_preds : np.ndarray
        Predictions before any modification (reused for unaffected cells).
    boxes : list
        Modification boxes, used to determine affected cells.
    models : dict
        Ensemble sub-models for the current fort.
    fcols : list[str]
        Ordered feature column list from training.
    """

    finished = pyqtSignal(np.ndarray)
    progress = pyqtSignal(str)

    def __init__(
        self,
        df_paths: pd.DataFrame,
        sdb_mod: dict,
        baseline_preds: np.ndarray,
        boxes: list,
        models: dict,
        fcols: list,
    ):
        super().__init__()
        self.df_paths       = df_paths
        self.sdb_mod        = sdb_mod
        self.baseline_preds = baseline_preds
        self.boxes          = boxes
        self.models         = models
        self.fcols          = fcols

    def run(self):
        """
        Determine which path cells fall within the viewshed of any
        modification box, recompute only those, and emit ``finished``.
        """
        path_xy  = self.df_paths[["x", "y"]].values
        affected = np.zeros(len(self.df_paths), dtype=bool)

        for x0, y0, x1, y1, _, _ in self.boxes:
            cx, cy    = (x0 + x1) / 2, (y0 + y1) / 2
            dists     = np.sqrt(
                (path_xy[:, 0] - cx) ** 2 + (path_xy[:, 1] - cy) ** 2
            )
            half_diag = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2) / 2
            affected |= dists < (VIEWSHED_R_INFER + half_diag)

        n_affected = int(affected.sum())
        n_total    = len(self.df_paths)
        self.progress.emit(f"Recomputing {n_affected:,} / {n_total:,} cells…")

        new_preds = self.baseline_preds.copy()
        if n_affected:
            feats = extract_batch(
                self.df_paths[affected].reset_index(drop=True),
                self.sdb_mod,
            )
            new_preds[affected] = run_predict(feats, self.models, self.fcols)

        self.finished.emit(new_preds)