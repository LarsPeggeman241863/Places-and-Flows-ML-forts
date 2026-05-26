"""
pipeline/preprocessing/cache_export.py — Places & Flows
=========================================================
Export per-fort grid DataFrames to cache/ for the training pipeline.

Expected by run_training.py:
    data/cache/spatial_db_{fort}.pkl    ← written by spatial_db.py
    data/cache/grid_train_{fort}.pkl    ← written here
    data/cache/grid_test_{fort}.pkl     ← written here
"""

from __future__ import annotations

import pickle

import pandas as pd

from config import CACHE_DIR, TRAIN_FORTS


def export_cache(
    grid_train: dict[str, pd.DataFrame],
    grid_test:  dict[str, pd.DataFrame],
) -> None:
    """
    Write per-fort train/test DataFrames to data/cache/.

    Parameters
    ----------
    grid_train : dict
        Fort name → training DataFrame.
    grid_test : dict
        Fort name → test DataFrame.
    """
    print("\n" + "=" * 70)
    print("Exporting cache for training pipeline")
    print("=" * 70)

    for fort, df in grid_train.items():
        path = CACHE_DIR / f"grid_train_{fort}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(df, fh)
        print(f"  grid_train_{fort}.pkl   — {len(df):,} cells")

    for fort, df in grid_test.items():
        path = CACHE_DIR / f"grid_test_{fort}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(df, fh)
        print(f"  grid_test_{fort}.pkl    — {len(df):,} cells")

    # Verify spatial_db files exist
    missing = [
        fort for fort in grid_train
        if not (CACHE_DIR / f"spatial_db_{fort}.pkl").exists()
    ]
    if missing:
        print(f"\n  WARNING: spatial_db missing for: {missing}")
    else:
        print(f"\n  All spatial_db files confirmed.")

    print(f"\n  Cache directory: {CACHE_DIR}")
    for p in sorted(CACHE_DIR.glob("*.pkl")):
        size_kb = p.stat().st_size / 1024
        print(f"    {p.name:<48} {size_kb:>8.1f} KB")