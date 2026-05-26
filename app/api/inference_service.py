"""
api/inference_service.py — Places & Flows
===========================================
Orchestration layer: the only file the frontend calls for inference.

The frontend never imports from ``inference`` or ``feature_engineering``
directly.  It calls the functions here and receives plain numpy arrays
or GeoDataFrames back.

Public surface
--------------
``compute_baseline``     — sequential baseline for a single fort.
``build_modified_db``    — apply edits and rebuild spatial DB.
``apply_literature_correction`` — post-prediction correction layer.
``InferenceService``     — async QThread wrapper.

Literature correction layer
----------------------------
The trained models are constrained by monotonicity during training
(see ensemble.py), but the *magnitude* of feature effects is still
learned from the sparse training data.  A post-prediction correction
layer adds a small additive adjustment based on the *change* in key
features between baseline and modified predictions.

This is explicitly a domain-knowledge layer, not a data-driven one.
Each coefficient is cited to the literature.  It is applied on top of
the model output, not instead of it.

The correction is proportional to feature *deltas* (modified − baseline),
so it has zero effect when nothing changes and scales with the magnitude
of the modification.  This makes it transparent and auditable.

Theoretical basis for correction coefficients:
  Buildings (+):  Ulrich (1983); incongruity/salience in natural contexts.
  Diversity (+):  Berlyne (1960, 1971); complexity-arousal relationship,
                  r > 0.85 for SCR in empirical studies.
  Enclosure (+):  Spatial boundary + diversity → arousal (Berlyne 1971).
  Water    (-):   Kaplan (1995) attention restoration theory.
  Openness (-):   Open restorative landscapes reduce sympathetic activation.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
from PyQt6.QtCore import QThread, pyqtSignal

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Literature correction coefficients
# ---------------------------------------------------------------------------
# Each entry: (feature_name, coefficient)
# Applied as: correction += coeff * (modified_feat - baseline_feat)
# Feature names must match columns output by extract_features.
# Coefficients are in phasic-Z units per unit feature change.

LITERATURE_CORRECTIONS: list[tuple[str, float]] = [
    ("vis_buildings_50m",     +0.008),
    ("vis_buildings_100m",    +0.005),
    ("enclosure_50m",         +0.006),
    ("vis_diversity_50m",     +0.007),
    ("vis_water_50m",         -0.004),
    ("water_prominence_50m",  -0.003),
    ("openness_50m",          -0.003),
    ("nature_ratio_50m",      -0.002),
    ("forest_immersion_50m",  -0.002),
]


# ---------------------------------------------------------------------------
# Baseline computation
# ---------------------------------------------------------------------------

def compute_baseline(
    df_paths: pd.DataFrame,
    spatial_db: dict,
    models: dict,
    fcols: list,
) -> np.ndarray:
    """
    Compute baseline phasic-Z predictions for all path cells.

    Note: literature correction is NOT applied to the baseline —
    it is only applied to the *delta* between baseline and modified,
    so the baseline remains a pure model output.

    Parameters
    ----------
    df_paths : pd.DataFrame
    spatial_db : dict
    models : dict
    fcols : list[str]

    Returns
    -------
    np.ndarray
        1-D array of baseline phasic-Z scores.
    """
    from feature_engineering.load_features import extract_batch
    from inference.predict import run_predict

    feats = extract_batch(df_paths, spatial_db)
    return run_predict(feats, models, fcols)


# ---------------------------------------------------------------------------
# Literature correction
# ---------------------------------------------------------------------------

def apply_literature_correction(
    baseline_feats: pd.DataFrame,
    modified_feats: pd.DataFrame,
    baseline_preds: np.ndarray,
    modified_preds: np.ndarray,
) -> np.ndarray:
    """
    Apply literature-informed additive correction to modified predictions.

    The correction is proportional to the *change* in each feature
    between baseline and modified landscapes.  It has zero effect when
    nothing changes and scales with modification magnitude.

    This is applied only to the affected cells (those recomputed by
    InferenceWorker) — unaffected cells keep their baseline value and
    receive no correction.

    Parameters
    ----------
    baseline_feats : pd.DataFrame
        Feature matrix for the affected cells at baseline.
    modified_feats : pd.DataFrame
        Feature matrix for the same cells after modification.
    baseline_preds : np.ndarray
        Model predictions for affected cells at baseline.
    modified_preds : np.ndarray
        Model predictions for affected cells after modification.

    Returns
    -------
    np.ndarray
        Corrected prediction array (same shape as modified_preds).
    """
    correction = np.zeros(len(modified_preds))

    for feat_name, coeff in LITERATURE_CORRECTIONS:
        if feat_name in baseline_feats.columns and feat_name in modified_feats.columns:
            delta      = (modified_feats[feat_name].values
                          - baseline_feats[feat_name].values)
            correction += coeff * delta

    return modified_preds + correction


# ---------------------------------------------------------------------------
# Spatial DB construction
# ---------------------------------------------------------------------------

def build_modified_db(
    gdf_cur: gpd.GeoDataFrame,
    sdb_base: dict,
) -> dict:
    """
    Rebuild the spatial database from a modified GeoDataFrame.

    Parameters
    ----------
    gdf_cur : gpd.GeoDataFrame
    sdb_base : dict

    Returns
    -------
    dict
    """
    from inference.overlay import build_spatial_db
    return build_spatial_db(gdf_cur, sdb_base)


# ---------------------------------------------------------------------------
# Async inference worker
# ---------------------------------------------------------------------------

class InferenceService(QThread):
    """
    Async inference worker with integrated literature correction.

    Runs feature extraction and prediction for affected cells, then
    applies ``apply_literature_correction`` before emitting results.

    Signals
    -------
    finished : np.ndarray
        Full corrected prediction array.
    progress : str
        Status string.
    """

    finished = pyqtSignal(np.ndarray)
    progress = pyqtSignal(str)

    def __init__(
        self,
        df_paths: pd.DataFrame,
        sdb_base: dict,
        sdb_mod: dict,
        baseline_preds: np.ndarray,
        boxes: list,
        models: dict,
        fcols: list,
    ):
        super().__init__()
        self.df_paths       = df_paths
        self.sdb_base       = sdb_base
        self.sdb_mod        = sdb_mod
        self.baseline_preds = baseline_preds
        self.boxes          = boxes
        self.models         = models
        self.fcols          = fcols

    def run(self):
        from feature_engineering.load_features import extract_batch
        from inference.predict import run_predict

        try:
            from config import VIEWSHED_R_INFER
        except ImportError:
            VIEWSHED_R_INFER = 200

        # Determine affected cells
        path_xy  = self.df_paths[["x", "y"]].values
        affected = np.zeros(len(self.df_paths), dtype=bool)

        for x0, y0, x1, y1, _, _ in self.boxes:
            cx, cy    = (x0 + x1) / 2, (y0 + y1) / 2
            dists     = np.sqrt(
                (path_xy[:, 0] - cx) ** 2 +
                (path_xy[:, 1] - cy) ** 2
            )
            half_diag = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2) / 2
            affected |= dists < (VIEWSHED_R_INFER + half_diag)

        n_affected = int(affected.sum())
        self.progress.emit(f"Recomputing {n_affected:,} / {len(self.df_paths):,} cells…")

        new_preds = self.baseline_preds.copy()

        if n_affected:
            affected_df = self.df_paths[affected].reset_index(drop=True)

            # Extract features at baseline and modified
            baseline_feats = extract_batch(affected_df, self.sdb_base)
            modified_feats = extract_batch(affected_df, self.sdb_mod)

            # Model predictions
            base_affected = run_predict(baseline_feats, self.models, self.fcols)
            mod_affected  = run_predict(modified_feats, self.models, self.fcols)

            # Apply literature correction
            corrected = apply_literature_correction(
                baseline_feats, modified_feats,
                base_affected,  mod_affected,
            )

            new_preds[affected] = corrected

        self.finished.emit(new_preds)