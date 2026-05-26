"""
pipeline/training/viewshed.py — Places & Flows
================================================
Elevation lookup and line-of-sight viewshed for the training pipeline.

Note: this is intentionally a separate copy from app/inference/viewshed.py.
The pipeline runs offline and can afford higher LOS_SAMPLES for accuracy.
The app runs live and trades some accuracy for speed.
Keep the two in sync if the algorithm changes.

LOS method
----------
For each target polygon we sample n_samples intermediate points along the
straight-line path from observer to target and query terrain elevation at
each.  If terrain rises above the sightline at any sample point the target
is marked as blocked.  Targets within 5 m are always visible.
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


def get_elevation_at(x: float, y: float, sdb: dict) -> float:
    """
    Return terrain elevation (m) at (x, y).

    Tries DSM raster first, falls back to polygon centroid KNN.
    """
    if HAS_RASTERIO and sdb.get("elevation_raster") is not None:
        try:
            row, col = rowcol(sdb["elevation_transform"], x, y)
            nrows, ncols = sdb["elevation_raster"].shape
            if 0 <= row < nrows and 0 <= col < ncols:
                v = float(sdb["elevation_raster"][row, col])
                if not np.isnan(v):
                    return v
        except Exception:
            pass
    _, idx = sdb["tree"].query([[x, y]], k=1)
    return float(sdb["elevation_polygon"][idx[0]])


def compute_line_of_sight(
    obs_x: float,
    obs_y: float,
    obs_elev: float,
    target_coords: np.ndarray,
    target_elevs: np.ndarray,
    sdb: dict,
    eye_height: float = 1.7,
    n_samples: int = 5,
) -> np.ndarray:
    """
    Determine which target polygons are visible from an observer.

    Parameters
    ----------
    obs_x, obs_y : float
        Observer projected coordinates.
    obs_elev : float
        Observer ground elevation (m).
    target_coords : (N, 2) array
        Target polygon centroid coordinates.
    target_elevs : (N,) array
        Target ground elevations.
    sdb : dict
        Spatial database (needed for intermediate elevation lookups).
    eye_height : float
        Observer eye height above ground (default 1.7 m).
    n_samples : int
        Intermediate sightline samples per ray.  Higher = more accurate,
        slower.  Use 5 for training, 3-4 for live inference.

    Returns
    -------
    np.ndarray
        Boolean array of shape (N,) — True where sightline is unobstructed.
    """
    n_targets = len(target_coords)
    visible   = np.ones(n_targets, dtype=bool)
    obs_eye_z = obs_elev + eye_height

    for i in range(n_targets):
        tx, ty = target_coords[i]
        tz     = target_elevs[i]
        dist   = np.sqrt((tx - obs_x) ** 2 + (ty - obs_y) ** 2)

        if dist < 5:
            continue  # always visible

        blocked = False
        for frac in np.linspace(0.1, 0.9, n_samples):
            sx = obs_x + frac * (tx - obs_x)
            sy = obs_y + frac * (ty - obs_y)
            sl = obs_eye_z + frac * (tz - obs_eye_z)
            if get_elevation_at(sx, sy, sdb) > sl:
                blocked = True
                break

        visible[i] = not blocked

    return visible