"""
pipeline/training/ensemble.py — Places & Flows
================================================
Train per-fort stacked ensemble models and smooth test labels.

Architecture
------------
Three base learners (XGBoost, RandomForest, GradientBoosting) are trained
on each fort's interpolated grid cells.  Their predictions on the training
set are column-stacked and a Ridge meta-learner finds the optimal linear
combination.

Regularisation philosophy
--------------------------
All base learners use shallower trees and stronger regularisation than
score-maximising defaults.  This trades a few R² points for smoother
prediction surfaces that respond more predictably to landscape feature
changes — which matters more than maximising R² for a what-if tool.

Monotonicity constraints (XGBoost only)
----------------------------------------
XGBoost supports hard monotonicity constraints that prevent the model
from learning relationships that contradict the environmental psychology
literature.  For example, the model is forbidden from learning that
increasing visible building fraction *decreases* arousal.

Constraints are defined as +1 (must increase arousal), -1 (must decrease),
or 0 (unconstrained).  They are applied per feature column using substring
matching against MONOTONE_PATTERNS in this file.

Theoretical basis for each constraint group:

  Buildings (+1): Built elements in natural/heritage contexts are visually
    incongruent and salient — Ulrich (1983), Kaplan & Kaplan (1989).

  Complexity / diversity (+1): Berlyne's (1960, 1971) collative variables
    framework — complexity and variance are primary arousal drivers.
    Confirmed for SCR by multiple studies (r > 0.85).

  Enclosure (+1): Spatially bounded environments with high diversity
    increase arousal through novelty and exploration motivation.

  Water (-1): Restorative environments theory (Kaplan, 1995) — water
    reduces arousal through attention restoration.

  Openness / nature ratio (-1): Open natural landscapes reduce arousal
    relative to complex built/mixed environments.

Leopold exclusion
-----------------
Leopold is never included in training — it is held out as an unseen
external validation site.  The exclusion is enforced by TRAIN_FORTS
in config.py.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore")

from config import TRAIN_FORTS, CACHE_DIR, MODEL_DIR


# ---------------------------------------------------------------------------
# Monotonicity constraint definitions
# ---------------------------------------------------------------------------
# Each entry is (substring_pattern, direction).
# direction: +1 = feature must increase arousal
#            -1 = feature must decrease arousal
#             0 = unconstrained (default)
#
# Applied to XGBoost only — RF and GB do not support this natively.
# The Ridge meta-learner is unconstrained but learns from the already-
# constrained XGBoost predictions.

MONOTONE_PATTERNS: list[tuple[str, int]] = [
    # Complexity / variance → arousal increases (Berlyne 1960, 1971)
    ("vis_diversity",     +1),
    ("vis_elev_range",    +1),
    ("local_elev_range",  +1),
    ("local_elev_std",    +1),
    ("enclosure",         +1),

    # Buildings → arousal increases (Ulrich 1983; incongruity/salience)
    ("vis_buildings",     +1),
    ("lc_buildings",      +1),
    ("dist_buildings_inv", +1),   # closer to buildings → higher arousal

    # Water → arousal decreases (Kaplan 1995; attention restoration)
    ("vis_water",         -1),
    ("water_prominence",  -1),
    ("dist_water_inv",    -1),    # closer to water → lower arousal

    # Openness / nature → arousal decreases (restorative environments)
    ("nature_ratio",      -1),
    ("openness",          -1),
    ("forest_immersion",  -1),
]


def _build_monotone_constraints(feature_cols: list[str]) -> dict[str, int]:
    """
    Build the XGBoost monotone_constraints dict from MONOTONE_PATTERNS.

    Features not matching any pattern get 0 (unconstrained).
    When a feature matches multiple patterns the last match wins
    (order MONOTONE_PATTERNS from least to most specific).

    Parameters
    ----------
    feature_cols : list[str]
        Ordered feature column list used for training.

    Returns
    -------
    dict mapping feature name → constraint direction (-1, 0, +1).
    """
    constraints = {col: 0 for col in feature_cols}
    for pattern, direction in MONOTONE_PATTERNS:
        for col in feature_cols:
            if pattern in col:
                constraints[col] = direction

    n_pos = sum(1 for v in constraints.values() if v == +1)
    n_neg = sum(1 for v in constraints.values() if v == -1)
    print(f"  Monotonicity constraints: {n_pos} positive, {n_neg} negative, "
          f"{len(feature_cols) - n_pos - n_neg} unconstrained")
    return constraints


def replace_bad_values(X: pd.DataFrame) -> pd.DataFrame:
    """Replace NaN and infinite values with column medians."""
    for col in X.columns:
        median = X[col].median()
        if pd.isna(median):
            median = 0.0
        X[col] = X[col].fillna(median).replace([np.inf, -np.inf], median)
    return X


def smooth_test_labels(df_test: pd.DataFrame) -> pd.DataFrame:
    """
    Apply a 15-m spatial moving average to test arousal values.

    Raw 10-m grid arousal means are noisy at cell level.  Smoothing
    reduces noise in the evaluation target without touching training data.
    Original values are preserved in ``arousal_original``.
    """
    print("\n" + "=" * 70)
    print("STEP 2 — Smoothing test labels (15-m spatial average)")
    print("=" * 70)

    df = df_test.copy()
    df["arousal_original"] = df["arousal"].copy()

    for fort in TRAIN_FORTS:
        mask   = df["fort"] == fort
        coords = df.loc[mask, ["x", "y"]].values
        vals   = df.loc[mask, "arousal"].values
        tree   = cKDTree(coords)

        smoothed = np.array([
            vals[tree.query_ball_point(coords[i], r=15)].mean()
            for i in range(len(coords))
        ])

        before_std = vals.std()
        after_std  = smoothed.std()
        print(f"  {fort}: σ {before_std:.4f} → {after_std:.4f} "
              f"(reduction {(1 - after_std / before_std) * 100:.1f}%)")
        df.loc[mask, "arousal"] = smoothed

    return df


def train_all_models(
    df_train: pd.DataFrame,
    df_test_smooth: pd.DataFrame,
) -> tuple[dict, list, dict]:
    """
    Train a stacked ensemble per fort and save to models/.

    Parameters
    ----------
    df_train : pd.DataFrame
        Combined training features (all forts).
    df_test_smooth : pd.DataFrame
        Smoothed test features (all forts).

    Returns
    -------
    models_dict : dict
        {fort: {"xgb", "rf", "gb", "meta"}}
    feature_cols : list[str]
    results : dict
        Per-fort performance metrics.
    """
    print("\n" + "=" * 70)
    print("STEP 3 — Training per-fort stacked ensembles")
    print("=" * 70)

    exclude      = {"fort", "x", "y", "arousal", "arousal_original"}
    feature_cols = sorted([c for c in df_train.columns if c not in exclude])

    print(f"  Feature count: {len(feature_cols)}")

    # Build monotonicity constraints once — same feature set for all forts
    mono_constraints = _build_monotone_constraints(feature_cols)
    # XGBoost wants a tuple in feature_cols order
    mono_tuple = tuple(mono_constraints[c] for c in feature_cols)

    X_train_all = replace_bad_values(df_train[feature_cols].copy())
    X_test_all  = replace_bad_values(df_test_smooth[feature_cols].copy())

    models_dict: dict = {}
    results:     dict = {}

    for fort in TRAIN_FORTS:
        print(f"\n  {'─' * 50}")
        print(f"  Fort: {fort}")
        print(f"  {'─' * 50}")

        tr_mask = df_train["fort"]       == fort
        te_mask = df_test_smooth["fort"] == fort

        X_tr = X_train_all[tr_mask].values
        y_tr = df_train.loc[tr_mask, "arousal"].values
        X_te = X_test_all[te_mask].values
        y_te     = df_test_smooth.loc[te_mask, "arousal"].values
        y_te_raw = df_test_smooth.loc[te_mask, "arousal_original"].values

        print(f"  Train: {len(X_tr):,}   Test: {len(X_te):,}")

        # Base learner 1: XGBoost with literature-informed monotonicity constraints
        print("  [1/3] XGBoost...", end="", flush=True)
        model_xgb = xgb.XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.03,
            subsample=0.7, colsample_bytree=0.6,
            min_child_weight=10, gamma=0.1,
            reg_alpha=0.5, reg_lambda=2.0,
            monotone_constraints=mono_tuple,
            random_state=42, n_jobs=-1,
        )
        model_xgb.fit(X_tr, y_tr, verbose=False)
        print(" done")

        # Base learner 2: Random Forest
        print("  [2/3] Random Forest...", end="", flush=True)
        model_rf = RandomForestRegressor(
            n_estimators=300, max_depth=8,
            min_samples_split=15, min_samples_leaf=8,
            max_features=0.5, random_state=42, n_jobs=-1,
        )
        model_rf.fit(X_tr, y_tr)
        print(" done")

        # Base learner 3: Gradient Boosting
        print("  [3/3] Gradient Boosting...", end="", flush=True)
        model_gb = GradientBoostingRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.7, min_samples_split=15, min_samples_leaf=8,
            random_state=42,
        )
        model_gb.fit(X_tr, y_tr)
        print(" done")

        # Meta-learner: Ridge on stacked base outputs
        meta_X_tr = np.column_stack([
            model_xgb.predict(X_tr),
            model_rf.predict(X_tr),
            model_gb.predict(X_tr),
        ])
        meta_X_te = np.column_stack([
            model_xgb.predict(X_te),
            model_rf.predict(X_te),
            model_gb.predict(X_te),
        ])
        meta = Ridge(alpha=5.0)
        meta.fit(meta_X_tr, y_tr)
        y_pred = meta.predict(meta_X_te)

        r2_s = r2_score(y_te,     y_pred)
        r2_r = r2_score(y_te_raw, y_pred)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        w    = meta.coef_

        print(f"\n  R²(smooth): {r2_s:.4f}  R²(raw): {r2_r:.4f}  "
              f"RMSE: {rmse:.4f}")
        print(f"  Meta weights — XGB: {w[0]:.3f}  RF: {w[1]:.3f}  GB: {w[2]:.3f}")

        fort_model = {"xgb": model_xgb, "rf": model_rf, "gb": model_gb, "meta": meta}
        models_dict[fort] = fort_model
        results[fort] = {
            "r2_smoothed": r2_s, "r2_original": r2_r, "rmse": rmse,
            "n_train": len(X_tr), "n_test": len(X_te), "meta_weights": w,
        }

        with open(MODEL_DIR / f"ensemble_{fort}.pkl", "wb") as fh:
            pickle.dump(fort_model, fh)

    with open(MODEL_DIR / "feature_cols.pkl", "wb") as fh:
        pickle.dump(feature_cols, fh)
    with open(MODEL_DIR / "results.pkl", "wb") as fh:
        pickle.dump(results, fh)

    return models_dict, feature_cols, results