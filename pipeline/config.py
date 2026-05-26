"""
pipeline/config.py — Places & Flows
=====================================
Shared configuration for the offline preprocessing and training pipelines.

All paths, grid parameters, fort definitions, and feature weighting
constants live here.  Both ``run_preprocessing.py`` and
``run_training.py`` import from this file — nothing is duplicated.

Feature weights
---------------
These weights encode domain knowledge from the environmental psychology
and emotional arousal literature.  They are applied during training by
creating amplified copies of feature columns, increasing the probability
that tree-based learners split on those features.

Theoretical basis:
  - Variance / complexity features (×1.5):
      Berlyne's (1960, 1971) collative variables framework establishes
      complexity and variance as primary drivers of physiological arousal.
      Visual complexity is positively correlated with SCR amplitude
      (r > 0.85 in multiple studies).  Features capturing landscape
      diversity and elevation variance are the closest proxies in this
      feature set.

  - Weather / time-of-day features (×1.2):
      Temperature directly modulates sweating and thus phasic SCR.
      Time-of-day captures circadian arousal rhythms and visitor
      behaviour patterns.  Solar radiation is EXCLUDED — it is a
      proxy for time-of-day rather than a genuine landscape signal
      and introduces a confound.

  - Building features (×1.1):
      Built elements in natural/heritage contexts are visually
      incongruent and salient.  Literature consistently shows urban
      elements shift arousal relative to natural baselines.

  - Distant viewshed features (×0.75):
      200 m viewshed features are reliable at training time but
      less sensitive to the localised edits a landscape architect
      would make.  Moderate downweighting keeps inference responsive
      to near-field changes.
"""

from __future__ import annotations
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

# pipeline/ lives at:  <project_root>/pipeline/
# so .parent resolves to <project_root>/
BASE_PATH   = Path(__file__).resolve().parent.parent

SPATIAL_DIR = BASE_PATH / "data" / "raw" / "Geojson-data"
PHYSIO_DIR = BASE_PATH / "data" / "raw" / "Skin-conductance-data"
DSM_DIR     = BASE_PATH / "DSM"          # set to None if no DSM rasters
CACHE_DIR   = BASE_PATH / "data" / "cache"
OUTPUT_DIR  = BASE_PATH / "outputs" / "eda_outputs"
MODEL_DIR   = BASE_PATH / "models"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Fort registry
# =============================================================================

# All four forts are preprocessed.
# Leopold is excluded from *training* (held out for external validation).
# That exclusion is enforced in run_training.py / training/ensemble.py.
ALL_FORTS   = ["Leopold", "Lier", "Roovere", "Sabina"]
TRAIN_FORTS = ["Lier", "Roovere", "Sabina"]

FORT_FILES: dict[str, str] = {
    "Leopold": "Leopold_landcover_elevation_geomorphon.geojson",
    "Lier":    "Lier_landcover_elevation_geomorphon.geojson",
    "Roovere": "Roovere_landcover_elevation_geomorphon.geojson",
    "Sabina":  "Sabina_landcover_elevation_geomorphon.geojson",
}

FORT_CRS: dict[str, str] = {
    "Leopold": "EPSG:31370",
    "Lier":    "EPSG:31370",
    "Roovere": "EPSG:28992",
    "Sabina":  "EPSG:28992",
}

# =============================================================================
# Grid / preprocessing parameters
# =============================================================================

GRID_RESOLUTION  = 5      # metres per cell side
MIN_SAMPLES      = 5      # raw measurements needed to seed a real cell
SMOOTH_SIGMA     = 2.5    # Gaussian sigma for spatial interpolation (in cells)
PHYSIO_SUBSAMPLE = 16     # 64 Hz → 4 Hz

# =============================================================================
# Training parameters
# =============================================================================

FORCE_REBUILD = False     # set True to ignore all feature caches

WEATHER_COLS = [
    "temperature", "humidity", "wind_speed", "precipitation"
    # NOTE: solar_radiation is intentionally excluded.
    # It proxies time-of-day rather than genuine landscape light exposure
    # and introduces a confound with visitor behaviour patterns.
    # Use hour_sin / hour_cos (time-of-day encoding) instead.
]

# =============================================================================
# Feature weights (domain-knowledge priors)
# =============================================================================
# Applied in training/feature_extraction.py by creating amplified feature
# copies.  Keys are substring patterns matched against feature names.
# A feature matching multiple patterns receives the highest matching weight.
#
# Setting a weight to 1.0 leaves the feature unchanged.
# Setting < 1.0 dampens it; > 1.0 amplifies it.

FEATURE_WEIGHTS: dict[str, float] = {
    # Complexity / variance — Berlyne collative variables (×1.5)
    # vis_diversity, vis_elev_range, local_elev_range, local_elev_std
    "diversity":   1.5,
    "elev_range":  1.5,
    "elev_std":    1.5,

    # Weather and time-of-day (×1.2)
    # temperature, humidity, wind, precipitation, hour_sin, hour_cos
    "w_temp":      1.2,
    "w_humid":     1.2,
    "w_wind":      1.2,
    "w_precip":    1.2,
    "hour_":       1.2,    # matches hour_sin and hour_cos

    # Built environment salience (×1.1)
    "buildings":   1.1,

    # Distant viewshed — less responsive to local edits (×0.75)
    "_200m":       1.05,
}