"""
config.py — Places & Flows
==========================
Central configuration: fort names, file paths, CRS mappings,
landcover class definitions, and spatial algorithm parameters.

All other modules import from here. If a fort is added, a path
changes, or a parameter is tuned, this is the only file to edit.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Fort registry
# ---------------------------------------------------------------------------

FORTS: list[str] = ["Lier", "Roovere", "Sabina"]
"""Active forts available for inference. Leopold excluded (no training data)."""

# ---------------------------------------------------------------------------
# Filesystem paths
# ---------------------------------------------------------------------------

# Current (assumes config.py lives inside app/)

BASE = Path(__file__).resolve().parent.parent.parent
"""Project root — one level above app/."""

CACHE_DIR  = BASE / "data" / "cache"
MODEL_DIR  = BASE / "models"
SPATIAL_DIR = BASE / "data" / "raw" / "Geojson-data"

# ---------------------------------------------------------------------------
# Per-fort GeoJSON filenames
# ---------------------------------------------------------------------------

FORT_FILES: dict[str, str] = {
    "Lier":    "Lier_landcover_elevation_geomorphon.geojson",
    "Roovere": "Roovere_landcover_elevation_geomorphon.geojson",
    "Sabina":  "Sabina_landcover_elevation_geomorphon.geojson",
}

# ---------------------------------------------------------------------------
# Per-fort coordinate reference systems
# ---------------------------------------------------------------------------

FORT_CRS: dict[str, str] = {
    "Lier":    "EPSG:31370",   # Belgian Lambert 72
    "Roovere": "EPSG:28992",   # Dutch RD New
    "Sabina":  "EPSG:28992",
}

# ---------------------------------------------------------------------------
# Landcover class definitions  {code: (label, hex_color)}
# ---------------------------------------------------------------------------

LC_LABELS: dict[int, tuple[str, str]] = {
    1: ("Buildings",   "#d9534f"),
    2: ("Roads",       "#888888"),
    3: ("Agriculture", "#c8e6c9"),
    4: ("Grass",       "#66bb6a"),
    6: ("Forest",      "#2e7d32"),
    7: ("Water",       "#42a5f5"),
    9: ("Other",       "#bdbdbd"),
}

# ---------------------------------------------------------------------------
# Spatial / viewshed algorithm parameters
# ---------------------------------------------------------------------------

EXPERIENCE_RADIUS: int   = 50
"""Radius (m) within which all cells are treated as visible (experiential zone)."""

VISUAL_RADIUS: int       = 200
"""Maximum line-of-sight range (m)."""

EYE_HEIGHT: float        = 1.7
"""Observer eye height above ground (m)."""

LOS_SAMPLES: int         = 4
"""Number of intermediate samples along each line-of-sight ray."""

HEX_SIZE: int            = 8
"""Hex glyph radius (m) used when rendering prediction maps."""

VIEWSHED_R_INFER: int    = 200
"""Viewshed radius used to determine which path cells are affected by a modification box."""