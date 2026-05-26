"""
inference/viewshed.py — Places & Flows
========================================
Terrain elevation lookup and hybrid viewshed computation.

This module is pure spatial geometry — no model, no GeoDataFrame,
no Qt.  It only needs the spatial database (coords, KD-tree, elevation
arrays) and the algorithm parameters from config.

Kept separate because:
* It is the most CPU-intensive part of feature extraction and the
  most likely target for future optimisation (precomputed cache, C
  extension, reduced LOS_SAMPLES for live inference, etc.).
* It has zero dependencies on the rest of the pipeline, making it
  easy to test and benchmark in isolation.
"""

from __future__ import annotations

import warnings

import numpy as np

warnings.filterwarnings("ignore")

try:
    from rasterio.transform import rowcol
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

# Algorithm parameters — imported from frontend config at call time
# to avoid a hard circular dependency.  Callers pass them explicitly
# or this module reads them lazily via _get_params().
_PARAMS: dict | None = None


def _get_params() -> dict:
    """
    Lazily load viewshed parameters from config.

    Returns a dict with keys: EXPERIENCE_RADIUS, VISUAL_RADIUS,
    EYE_HEIGHT, LOS_SAMPLES.
    """
    global _PARAMS
    if _PARAMS is None:
        try:
            from config import (
                EXPERIENCE_RADIUS, VISUAL_RADIUS,
                EYE_HEIGHT, LOS_SAMPLES,
            )
            _PARAMS = dict(
                EXPERIENCE_RADIUS=EXPERIENCE_RADIUS,
                VISUAL_RADIUS=VISUAL_RADIUS,
                EYE_HEIGHT=EYE_HEIGHT,
                LOS_SAMPLES=LOS_SAMPLES,
            )
        except ImportError:
            # Sensible defaults if config is not on sys.path
            _PARAMS = dict(
                EXPERIENCE_RADIUS=50,
                VISUAL_RADIUS=200,
                EYE_HEIGHT=1.7,
                LOS_SAMPLES=4,
            )
    return _PARAMS


# ---------------------------------------------------------------------------
# Elevation lookup
# ---------------------------------------------------------------------------

def elevation_at(x: float, y: float, sdb: dict) -> float:
    """
    Return the terrain elevation at (x, y).

    Lookup strategy (in order of preference):
    1. Raster lookup via rasterio (sub-metre accuracy).
    2. Nearest-neighbour fallback using polygon centroid elevation array.

    Parameters
    ----------
    x, y : float
        Projected coordinates in the fort's native CRS.
    sdb : dict
        Spatial database for the current fort.

    Returns
    -------
    float
        Elevation in metres.
    """
    if HAS_RASTERIO and sdb.get("elevation_raster") is not None:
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
# Hybrid viewshed
# ---------------------------------------------------------------------------

def hybrid_viewshed(
    obs_x: float,
    obs_y: float,
    obs_elev: float,
    sdb: dict,
) -> dict:
    """
    Compute a hybrid viewshed from an observer position.

    Two-zone model
    --------------
    * **Experiential zone** (≤ ``EXPERIENCE_RADIUS`` m): all cells
      treated as visible regardless of terrain — the visitor is
      immersed in the immediate surroundings.
    * **Visual zone** (``EXPERIENCE_RADIUS`` < d ≤ ``VISUAL_RADIUS``):
      line-of-sight ray cast with ``LOS_SAMPLES`` intermediate checks.
      A cell is visible if no intermediate point exceeds the
      observer–target sight line elevation.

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
        Keyed by radius (50, 100, 200).  Each entry:
        ``visible_idx`` (np.ndarray of int indices into sdb arrays),
        ``n_candidates`` (int), ``n_visible`` (int).
    """
    p = _get_params()
    EXPERIENCE_RADIUS = p["EXPERIENCE_RADIUS"]
    VISUAL_RADIUS     = p["VISUAL_RADIUS"]
    EYE_HEIGHT        = p["EYE_HEIGHT"]
    LOS_SAMPLES       = p["LOS_SAMPLES"]

    pt    = np.array([[obs_x, obs_y]])
    obs_z = obs_elev + EYE_HEIGHT

    all_idx = np.array(sdb["tree"].query_ball_point(pt, r=VISUAL_RADIUS)[0])
    if len(all_idx) == 0:
        return {
            r: {"visible_idx": np.array([], dtype=int),
                "n_candidates": 0,
                "n_visible":    0}
            for r in [50, 100, 200]
        }

    all_coords = sdb["coords"][all_idx]
    all_dists  = np.sqrt(
        (all_coords[:, 0] - obs_x) ** 2 +
        (all_coords[:, 1] - obs_y) ** 2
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