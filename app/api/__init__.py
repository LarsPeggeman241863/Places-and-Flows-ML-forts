"""
api/__init__.py — Places & Flows
==================================
Public surface of the API layer.

The frontend imports everything it needs from here.
Nothing in frontend/ should import from inference/ or
feature_engineering/ directly.

    from api import FortService, FortData
    from api import InferenceService, compute_baseline, build_modified_db
    from api import apply_overlay
"""

from api.fort_service      import FortService, FortData
from api.inference_service import InferenceService, compute_baseline, build_modified_db

# apply_overlay is called by the frontend (app_window) on each mouse-release
# to keep gdf_cur up to date.  Routing it through api/ keeps the import
# boundary clean.
from inference.overlay import apply_overlay

__all__ = [
    "FortService",
    "FortData",
    "InferenceService",
    "compute_baseline",
    "build_modified_db",
    "apply_overlay",
]