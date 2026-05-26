"""
inference/predict.py — Places & Flows
=======================================
Stacked ensemble prediction and async inference worker.

``run_predict`` is the pure model call — features in, predictions out.

``InferenceWorker`` is the QThread wrapper that runs the full
affected-cell pipeline asynchronously so the UI never freezes:
  1. Determine which path cells are near any painted edit.
  2. Re-extract features for those cells only (via feature_engineering).
  3. Run ``run_predict`` on the affected subset.
  4. Emit the full updated prediction array.

The worker lives here (not in the UI layer) because it is inference
infrastructure — it knows about models, feature columns, and spatial
databases, none of which the frontend should touch directly.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from PyQt6.QtCore import QThread, pyqtSignal

warnings.filterwarnings("ignore")

try:
    from config import VIEWSHED_R_INFER
except ImportError:
    VIEWSHED_R_INFER = 200


def run_predict(
    feats_df: pd.DataFrame,
    models: dict,
    fcols: list,
) -> np.ndarray:
    """
    Run the stacked ensemble and return phasic-Z predictions.

    Architecture
    ------------
    Three base learners (XGBoost, RandomForest, GradientBoosting)
    each produce a 1-D prediction vector.  These are column-stacked
    and fed to a Ridge meta-learner to produce the final output.

    Missing features (columns absent from training) are filled with
    0.0 so inference works even if the feature set evolves.

    Parameters
    ----------
    feats_df : pd.DataFrame
        Feature matrix — one row per path cell, one column per feature.
        Output of ``feature_engineering.load_features.extract_batch``.
    models : dict
        Keys: ``"xgb"``, ``"rf"``, ``"gb"``, ``"meta"``.
    fcols : list[str]
        Ordered feature column list saved at training time.

    Returns
    -------
    np.ndarray
        1-D float array of predicted phasic-Z scores, one per input row.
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


class InferenceWorker(QThread):
    """
    Background QThread: feature extraction + prediction for affected cells.

    Only path cells whose viewshed overlaps a painted edit are
    recomputed.  All other cells retain their baseline prediction,
    making repeated what-if edits fast even on large forts.

    Signals
    -------
    finished : np.ndarray
        Full prediction array (baseline values for unaffected cells,
        new values for affected cells).
    progress : str
        Human-readable status string emitted before heavy computation.

    Parameters
    ----------
    df_paths : pd.DataFrame
        All path grid points for the current fort (x, y, fort, ...).
    sdb_mod : dict
        Spatial database rebuilt from the modified GeoDataFrame.
    baseline_preds : np.ndarray
        Predictions before any modification — reused for unaffected cells.
    boxes : list of (x0, y0, x1, y1, lc_code, elev_offset)
        Bounding boxes of each edit, used for fast affected-cell lookup.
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
        Compute the affected cell mask, re-extract features, predict,
        and emit the result.

        Affected cell determination uses bounding-box centre distances
        + half-diagonal as a fast conservative approximation.  Cells
        within ``VIEWSHED_R_INFER`` of any edit bounding box are flagged.
        """
        # Import here to avoid circular imports at module level
        from feature_engineering.load_features import extract_batch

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