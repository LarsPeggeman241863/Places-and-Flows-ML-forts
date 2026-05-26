"""
pipeline/preprocessing/spatial_db.py — Places & Flows
=======================================================
Build and cache the spatial lookup database for each fort.

The spatial database is a dict containing:
    tree               — cKDTree of polygon centroids (projected CRS)
    coords             — (N, 2) centroid coordinate array
    landcover          — (N,) landcover class integer codes
    elevation_polygon  — (N,) polygon-level mean elevation (fallback)
    elevation_raster   — 2-D float array from DSM raster, or None
    elevation_transform — rasterio Affine transform, or None
    fort_crs           — projected CRS string
    fort_name          — fort identifier string

Cached to data/cache/spatial_db_{fort}.pkl.
Set FORCE_REBUILD = True in config.py to regenerate from source.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import geopandas as gpd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    print("Warning: rasterio not installed — elevation rasters will not be used.")
    HAS_RASTERIO = False

from config import (
    CACHE_DIR, DSM_DIR, FORT_CRS, FORCE_REBUILD,
)


def find_dsm_for_fort(fort_name: str, gdf: gpd.GeoDataFrame):
    """
    Search DSM_DIR recursively for a GeoTIFF whose spatial extent covers
    the fort centroid.

    Returns the matching Path, or None if not found or rasterio unavailable.
    """
    if DSM_DIR is None or not DSM_DIR.exists() or not HAS_RASTERIO:
        return None

    gdf_proj = gdf.to_crs(FORT_CRS[fort_name])
    bounds   = gdf_proj.total_bounds
    cx       = (bounds[0] + bounds[2]) / 2
    cy       = (bounds[1] + bounds[3]) / 2

    tif_files = list(DSM_DIR.rglob("*.tif")) + list(DSM_DIR.rglob("*.tiff"))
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


def build_spatial_db(
    fort_name: str,
    gdf: gpd.GeoDataFrame,
    dsm_path=None,
) -> dict:
    """
    Build and cache the spatial lookup database for one fort.

    Parameters
    ----------
    fort_name : str
    gdf : gpd.GeoDataFrame
        Raw (WGS84) landcover GeoDataFrame.
    dsm_path : Path or None
        Optional DSM raster path from ``find_dsm_for_fort``.

    Returns
    -------
    dict
        Spatial database ready for feature extraction and inference.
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