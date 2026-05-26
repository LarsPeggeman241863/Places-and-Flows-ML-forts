"""
run_training.py — Places & Flows
==================================
Entry point for Stage 2: feature extraction, model training, evaluation.

Reads from data/cache/ (produced by run_preprocessing.py).
Writes to models/ and data/cache/v10_*.

Run from the pipeline/ directory:
    cd pipeline
    python run_training.py
"""

import sys
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import TRAIN_FORTS, CACHE_DIR, MODEL_DIR
from training.feature_extraction import extract_all_features
from training.ensemble           import smooth_test_labels, train_all_models
from training.importance         import report_feature_importance
from training.sanity_checks      import run_sanity_checks


def load_cached_data():
    """Load spatial databases and grid DataFrames from cache."""
    print("=" * 70)
    print("STEP 0 — Loading cached data")
    print("=" * 70)

    spatial_dbs, grids_train, grids_test = {}, {}, {}
    for fort in TRAIN_FORTS:
        with open(CACHE_DIR / f"spatial_db_{fort}.pkl",  "rb") as f:
            spatial_dbs[fort]  = pickle.load(f)
        with open(CACHE_DIR / f"grid_train_{fort}.pkl", "rb") as f:
            grids_train[fort]  = pickle.load(f)
        with open(CACHE_DIR / f"grid_test_{fort}.pkl",  "rb") as f:
            grids_test[fort]   = pickle.load(f)
        print(f"  {fort}: train={len(grids_train[fort]):,}  "
              f"test={len(grids_test[fort]):,}")

    return spatial_dbs, grids_train, grids_test


def print_results_summary(results: dict) -> None:
    """Print a formatted per-fort performance table."""
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n  {'Fort':<12} {'Train':>8} {'Test':>8} "
          f"{'R²(smooth)':>12} {'R²(raw)':>10} {'RMSE':>8}")
    print(f"  {'─' * 62}")

    import numpy as np
    for fort, r in results.items():
        print(f"  {fort:<12} {r['n_train']:>8,} {r['n_test']:>8,} "
              f"{r['r2_smoothed']:>12.4f} {r['r2_original']:>10.4f} "
              f"{r['rmse']:>8.4f}")

    mean_s = np.mean([r["r2_smoothed"] for r in results.values()])
    mean_r = np.mean([r["r2_original"] for r in results.values()])
    print(f"  {'─' * 62}")
    print(f"  {'Mean':<30} {mean_s:>12.4f} {mean_r:>10.4f}")

    print("""
  Interpreting scores
  ────────────────────
  R²(smooth): performance against 15-m averaged labels — partly inflated
              by spatial autocorrelation in the smoothed training data.
  R²(raw):    the harder, more honest metric against original cell labels.

  For this project the sanity check pass rate is the primary criterion:
  does predicted arousal respond correctly to landscape modifications?
""")


def main():
    print("=" * 70)
    print("Places & Flows — Training Pipeline")
    print("=" * 70)

    spatial_dbs, grids_train, grids_test = load_cached_data()

    df_train, df_test = extract_all_features(grids_train, grids_test, spatial_dbs)

    df_test_smooth = smooth_test_labels(df_test)

    models, feature_cols, results = train_all_models(df_train, df_test_smooth)

    report_feature_importance(models, feature_cols)

    sanity = run_sanity_checks(models, feature_cols, spatial_dbs, grids_test)

    print_results_summary(results)

    # Save processed DataFrames for downstream inference / visualisation
    with open(CACHE_DIR / "v10_df_train.pkl", "wb") as f:
        pickle.dump(df_train, f)
    with open(CACHE_DIR / "v10_df_test_smoothed.pkl", "wb") as f:
        pickle.dump(df_test_smooth, f)

    print("=" * 70)
    print(f"All outputs saved.")
    print(f"  Models : {MODEL_DIR}/")
    print(f"  Cache  : {CACHE_DIR}/v10_*")
    print("=" * 70)


if __name__ == "__main__":
    main()