"""
inference/overlay.py — Places & Flows
=======================================
Geometry overlay and spatial database construction.

Responsibilities
----------------
* ``apply_overlay`` — splits fort polygons at painted edit boundaries
  and reassigns landcover class / elevation inside each edit geometry.
* ``build_spatial_db`` — rebuilds the KD-tree and array view from a
  modified GeoDataFrame so feature extraction sees the new landcover.

Both functions are pure geometry — no model, no Qt, no feature logic.
Kept separate so overlay logic can be tested and optimised without
touching the prediction pipeline.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")


def apply_overlay(
    gdf_base: gpd.GeoDataFrame,
    edits: list[dict],
    fort_crs: str,
) -> gpd.GeoDataFrame:
    """
    Apply a list of painted edits to a GeoDataFrame incrementally.

    For each edit the function splits every intersecting polygon into:
    * an **inside** fragment — assigned the new landcover class and
      elevation offset from the edit.
    * an **outside** fragment — unchanged.

    Slivers below 0.1 m² are discarded to avoid geometry noise.

    Designed for incremental use: pass ``gdf_cur`` (already modified)
    with a single-element ``edits`` list on each mouse-release rather
    than replaying all edits from ``gdf_base`` every time.

    Parameters
    ----------
    gdf_base : gpd.GeoDataFrame
        Input landcover layer (may already be a modified gdf_cur).
    edits : list of dict
        Each dict must contain:
        - ``"geometry"``        : Shapely geometry (brush stroke buffer).
        - ``"landcover_class"`` : int landcover code to assign inside.
        - ``"elev_offset"``     : float elevation delta (default 0).
    fort_crs : str
        CRS string — kept for API compatibility, not used internally
        (gdf_base already carries its CRS).

    Returns
    -------
    gpd.GeoDataFrame
        New GeoDataFrame with centroid_x / centroid_y columns added.
    """
    gdf = gdf_base.copy()

    for edit in edits:
        stroke_geom     = edit["geometry"]
        lc_code         = edit["landcover_class"]
        elev_offset     = float(edit.get("elev_offset", 0))
        intersects_mask = gdf.geometry.intersects(stroke_geom)

        if not intersects_mask.any():
            continue

        new_rows = []
        drop_idx = []

        for idx in gdf[intersects_mask].index:
            orig_geom = gdf.loc[idx, "geometry"]
            orig_elev = float(gdf.loc[idx, "elevation_mean"])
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
    Rebuild spatial database arrays and KD-tree from a modified GeoDataFrame.

    Only the mutable arrays (landcover, elevation, coordinates, tree)
    are rebuilt.  Static fields such as raster arrays are carried over
    from ``sdb_base`` unchanged.

    Note on elevation raster
    ------------------------
    The original raster is carried over unchanged.  Painted elevation
    offsets are reflected in ``elevation_polygon`` (the KNN fallback)
    but not in the raster.  For forts without a DSM raster this makes
    no difference.  For forts with a raster the LOS raycast uses the
    original terrain — painted buildings affect landcover features
    but not sightline obstruction via elevation.  This is a known
    limitation; full raster patching caused instability on Windows.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Modified landcover layer (output of ``apply_overlay``).
    sdb_base : dict
        Original spatial database to inherit static fields from.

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