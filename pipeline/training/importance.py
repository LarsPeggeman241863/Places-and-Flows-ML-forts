"""
pipeline/training/importance.py — Places & Flows
==================================================
Feature importance analysis using XGBoost gain scores.

Features are grouped into thematic categories so the report is readable
at a glance.  Both category totals and top individual features are shown.
"""

from __future__ import annotations

import pandas as pd

from config import TRAIN_FORTS


def assign_category(feature_name: str) -> str:
    """Map a feature name to a thematic category string."""
    n = feature_name.lower()
    if "water" in n and "forest" in n: return "Water × Forest"
    if "water"        in n: return "Water"
    if "forest"       in n: return "Forest"
    if "agriculture"  in n: return "Agriculture"
    if "grass"        in n: return "Grass"
    if "building"     in n: return "Buildings"
    if "elev"         in n: return "Elevation / Variance"
    if "diversity"    in n: return "Diversity / Variance"
    if any(k in n for k in ("openness", "vista", "enclosure")): return "Spatial Structure"
    if any(k in n for k in ("w_", "temp_x", "humidity", "wind", "hour")): return "Weather / Time"
    if "nature_ratio" in n: return "Nature Balance"
    if "gradient"     in n: return "Gradient"
    return "Other"


def report_feature_importance(
    models_dict: dict,
    feature_cols: list,
) -> None:
    """
    Print grouped feature importance for each fort.

    Parameters
    ----------
    models_dict : dict
        {fort: {"xgb", ...}} from ensemble.train_all_models.
    feature_cols : list[str]
        Ordered feature column list from training.
    """
    print("\n" + "=" * 70)
    print("STEP 4 — Feature importance (XGBoost gain)")
    print("=" * 70)

    for fort in TRAIN_FORTS:
        print(f"\n  {fort}:")
        importances = models_dict[fort]["xgb"].feature_importances_

        df_imp = pd.DataFrame({
            "feature":    feature_cols,
            "importance": importances,
            "category":   [assign_category(f) for f in feature_cols],
        }).sort_values("importance", ascending=False)

        cat_totals = (
            df_imp.groupby("category")["importance"]
            .sum()
            .sort_values(ascending=False)
        )
        total = cat_totals.sum()

        print(f"    {'Category':<26} {'Importance':>10}  {'Share':>6}")
        print(f"    {'─' * 46}")
        for category, value in cat_totals.items():
            print(f"    {category:<26} {value:>10.4f}  {value/total*100:>5.1f}%")

        print(f"\n    Top 10 individual features:")
        for _, row in df_imp.head(10).iterrows():
            print(f"      {row['feature']:<44} {row['importance']:.4f}  [{row['category']}]")