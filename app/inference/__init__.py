"""
inference/__init__.py — Places & Flows
========================================
Public surface of the inference package.

Nothing outside this package imports from submodules directly.
All consumers (api layer, tests) use:

    from inference import run_predict, InferenceWorker
    from inference import apply_overlay, build_spatial_db
    from inference import hybrid_viewshed, elevation_at
    from inference import extract_batch_parallel
"""

from inference.viewshed import elevation_at, hybrid_viewshed
from inference.overlay  import apply_overlay, build_spatial_db
from inference.predict  import run_predict, InferenceWorker
from inference.parallel import extract_batch_parallel

__all__ = [
    "elevation_at",
    "hybrid_viewshed",
    "apply_overlay",
    "build_spatial_db",
    "run_predict",
    "InferenceWorker",
    "extract_batch_parallel",
]