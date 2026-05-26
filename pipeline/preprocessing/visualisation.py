"""
pipeline/preprocessing/visualisation.py — Places & Flows
==========================================================
EDA plots: arousal heatmap and train/test spatial split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import OUTPUT_DIR


def plot_arousal_heatmap(
    heatmap: np.ndarray,
    x_bins: np.ndarray,
    y_bins: np.ndarray,
    fort_name: str,
) -> None:
    """
    Render the seeded arousal heatmap (real cells only, before interpolation).

    Saved to outputs/eda_outputs/{fort}_arousal_heatmap.png.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    extent  = (x_bins[0], x_bins[-1], y_bins[0], y_bins[-1])
    im = ax.imshow(heatmap, extent=extent, origin="lower",
                   cmap="RdYlGn", aspect="equal", interpolation="bilinear")
    plt.colorbar(im, ax=ax, label="Mean phasic arousal")
    ax.set_title(f"{fort_name} — Arousal heatmap (real cells only)",
                 fontweight="bold")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fort_dir = OUTPUT_DIR / fort_name
    fort_dir.mkdir(parents=True, exist_ok=True)
    path = fort_dir / f"{fort_name}_arousal_heatmap.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    Saved {path.name}")


def plot_train_test_split(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    fort_name: str,
) -> None:
    """
    Scatter showing spatial distribution of train (interpolated) vs
    test (real) cells.

    Saved to outputs/eda_outputs/{fort}/{fort}_train_test_split.png.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(df_train["x"], df_train["y"], c="steelblue", s=4,
               alpha=0.4, label=f"Train — interpolated  (n={len(df_train):,})")
    ax.scatter(df_test["x"],  df_test["y"],  c="tomato",    s=8,
               alpha=0.8, label=f"Test — real data      (n={len(df_test):,})")
    ax.set_title(f"{fort_name} — Train / test split", fontweight="bold")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_aspect("equal")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fort_dir = OUTPUT_DIR / fort_name
    fort_dir.mkdir(parents=True, exist_ok=True)
    path = fort_dir / f"{fort_name}_train_test_split.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    Saved {path.name}")