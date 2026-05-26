"""
api/fort_service.py — Places & Flows
======================================
Fort data loading, caching, and baseline precomputation.

This is the former ``fort_manager.py`` promoted into the API layer.
The frontend never loads files directly — it calls ``FortService``
and receives clean data objects.

Responsibilities
----------------
* Load models, spatial DBs, GeoJSONs, and test DataFrames from disk.
* Cache ``FortData`` objects so repeated fort switches cost nothing.
* Cache baseline predictions on ``FortData.base_preds`` after first
  computation so switching back to a visited fort is instant.
* Provide ``precompute_all_async`` to warm the cache for all forts
  in the background while the user works on the first one.

The frontend only calls:
    service = FortService()
    data    = service.get_fort_data("Lier")
    service.precompute_all_async(skip_fort="Lier", on_fort_ready=cb)
"""

from __future__ import annotations

import pickle
import sys
import warnings
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from PyQt6.QtCore import QThread, pyqtSignal

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

class FortData:
    """
    Plain data container for one fort's runtime assets.

    Attributes
    ----------
    fort : str
    gdf : gpd.GeoDataFrame
        Landcover / elevation polygons in the fort's native CRS.
    spatial_db : dict
        KD-tree, coordinate arrays, landcover and elevation arrays.
    df_paths : pd.DataFrame
        Grid-aggregated test path points.
    models : dict
        Trained sub-estimators: ``"xgb"``, ``"rf"``, ``"gb"``, ``"meta"``.
    base_preds : np.ndarray or None
        Cached baseline predictions.  None until first computed.
    """

    def __init__(
        self,
        fort: str,
        gdf: gpd.GeoDataFrame,
        spatial_db: dict,
        df_paths: pd.DataFrame,
        models: dict,
    ):
        self.fort        = fort
        self.gdf         = gdf
        self.spatial_db  = spatial_db
        self.df_paths    = df_paths
        self.models      = models
        self.base_preds: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Background precompute worker
# ---------------------------------------------------------------------------

class PrecomputeWorker(QThread):
    """
    QThread: compute baseline predictions for all unvisited forts.

    Emits ``fort_ready(fort_name)`` as each fort completes so the
    frontend can update a status label in real time.
    """

    fort_ready = pyqtSignal(str)

    def __init__(self, service: "FortService", fcols: list, skip_fort: str):
        super().__init__()
        self.service   = service
        self.fcols     = fcols
        self.skip_fort = skip_fort

    def run(self):
        from feature_engineering.load_features import extract_batch
        from inference.predict import run_predict

        try:
            from config import FORTS
        except ImportError:
            return

        for fort in FORTS:
            if fort == self.skip_fort:
                continue
            data = self.service.get_fort_data(fort)
            if data.base_preds is None:
                feats           = extract_batch(data.df_paths, data.spatial_db)
                data.base_preds = run_predict(feats, data.models, self.fcols)
            self.fort_ready.emit(fort)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class FortService:
    """
    Loads and holds all per-fort assets for the application session.

    All file I/O happens in ``__init__``.  After construction the
    frontend calls ``get_fort_data(fort)`` for a ``FortData`` object
    and ``precompute_all_async`` to warm the baseline cache in the
    background.

    Raises
    ------
    SystemExit
        If a required model or cache file is missing.
    """

    def __init__(self):
        try:
            from config import (
                FORTS, CACHE_DIR, MODEL_DIR, SPATIAL_DIR,
                FORT_FILES, FORT_CRS,
            )
            self._forts      = FORTS
            self._cache_dir  = CACHE_DIR
            self._model_dir  = MODEL_DIR
            self._spatial_dir = SPATIAL_DIR
            self._fort_files = FORT_FILES
            self._fort_crs   = FORT_CRS
        except ImportError as e:
            sys.exit(f"config.py not found or incomplete: {e}")

        self._fort_data: dict[str, FortData] = {}
        self.fcols: list[str]   = self._load_feature_cols()
        self.results: dict      = self._load_results()
        self._all_models: dict  = self._load_all_models()
        self._spatial_dbs: dict = self._load_spatial_dbs()
        self._test_dfs: dict    = self._load_test_dfs()
        self._gdfs: dict        = self._load_gdfs()
        self._precompute_worker: Optional[PrecomputeWorker] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_fort_data(self, fort: str) -> FortData:
        """
        Return the ``FortData`` container for *fort*.

        Created on first call and cached indefinitely.  Baseline
        predictions are NOT computed here — they are filled in either
        by the UI (``BaselineWorker``) or by ``PrecomputeWorker``.
        """
        if fort not in self._fort_data:
            self._fort_data[fort] = FortData(
                fort       = fort,
                gdf        = self._gdfs[fort],
                spatial_db = self._spatial_dbs[fort],
                df_paths   = self._test_dfs[fort],
                models     = self._all_models[fort],
            )
        return self._fort_data[fort]

    def precompute_all_async(
        self,
        skip_fort: str,
        on_fort_ready=None,
    ):
        """
        Start background baseline computation for all unvisited forts.

        Safe to call multiple times — a running worker is not restarted.

        Parameters
        ----------
        skip_fort : str
            Fort the UI has already loaded; skipped to avoid duplicate work.
        on_fort_ready : callable, optional
            Called with ``(fort_name: str)`` when each fort completes.
        """
        if self._precompute_worker and self._precompute_worker.isRunning():
            return
        self._precompute_worker = PrecomputeWorker(self, self.fcols, skip_fort)
        if on_fort_ready:
            self._precompute_worker.fort_ready.connect(on_fort_ready)
        self._precompute_worker.start()

    # ------------------------------------------------------------------
    # Private loaders
    # ------------------------------------------------------------------

    def _load_feature_cols(self) -> list:
        path = self._model_dir / "feature_cols.pkl"
        if not path.exists():
            sys.exit(f"Feature cols not found: {path}\nRun the training pipeline first.")
        with open(path, "rb") as f:
            return pickle.load(f)

    def _load_results(self) -> dict:
        path = self._model_dir / "results.pkl"
        if not path.exists():
            sys.exit(f"Results not found: {path}\nRun the training pipeline first.")
        with open(path, "rb") as f:
            return pickle.load(f)

    def _load_all_models(self) -> dict:
        models = {}
        for fort in self._forts:
            path = self._model_dir / f"ensemble_{fort}.pkl"
            if not path.exists():
                sys.exit(f"Model not found: {path}\nRun the training pipeline first.")
            with open(path, "rb") as f:
                models[fort] = pickle.load(f)
        return models

    def _load_spatial_dbs(self) -> dict:
        dbs = {}
        for fort in self._forts:
            path = self._cache_dir / f"spatial_db_{fort}.pkl"
            if not path.exists():
                sys.exit(f"Spatial DB not found: {path}\nRun feature engineering first.")
            with open(path, "rb") as f:
                dbs[fort] = pickle.load(f)
        return dbs

    def _load_test_dfs(self) -> dict:
        smoothed_path = self._cache_dir / "v10_df_test_smoothed.pkl"
        if not smoothed_path.exists():
            self._rebuild_smoothed_test(smoothed_path)
        with open(smoothed_path, "rb") as f:
            df_all: pd.DataFrame = pickle.load(f)
        return {
            fort: df_all[df_all["fort"] == fort].copy().reset_index(drop=True)
            for fort in self._forts
        }

    def _load_gdfs(self) -> dict:
        gdfs = {}
        for fort in self._forts:
            path = self._spatial_dir / self._fort_files[fort]
            if not path.exists():
                sys.exit(f"GeoJSON not found: {path}")
            gdf = gpd.read_file(path).to_crs(self._fort_crs[fort])
            gdf["centroid_x"] = gdf.geometry.centroid.x
            gdf["centroid_y"] = gdf.geometry.centroid.y
            gdfs[fort] = gdf
        return gdfs

    def _rebuild_smoothed_test(self, out_path) -> None:
        """Rebuild smoothed test DataFrame from per-fort feature caches."""
        frames = []
        for fort in self._forts:
            p = self._cache_dir / f"v10_features_test_{fort}.pkl"
            with open(p, "rb") as f:
                frames.append(pickle.load(f))
        df_test = pd.concat(frames, ignore_index=True)
        df_test["arousal_original"] = df_test["arousal"].copy()
        for fort in self._forts:
            mask   = df_test["fort"] == fort
            coords = df_test.loc[mask, ["x", "y"]].values
            vals   = df_test.loc[mask, "arousal"].values
            tree   = cKDTree(coords)
            smoothed = np.array([
                vals[tree.query_ball_point(coords[i], r=15)].mean()
                for i in range(len(coords))
            ])
            df_test.loc[mask, "arousal"] = smoothed
        with open(out_path, "wb") as f:
            pickle.dump(df_test, f)