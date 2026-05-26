"""
feature_engineering/load_features.py — Places & Flows
=======================================================
Spatial feature extraction for individual grid points and batches.

Computes the full ~96-feature vector used by the stacked ensemble:
- Local landcover one-hot encoding
- Elevation context (above mean/min, range, std, normalised position)
- Distance to each landcover class (raw, inverse, log)
- Viewshed composition at 50 / 100 / 200 m radii
- Composite landscape indices (enclosure, vista, water prominence, etc.)
- Cross-scale gradient features
- Optional weather × spatial interaction features

This module calls into ``inference.viewshed`` for the LOS computation
but is otherwise self-contained.  It has no dependency on the model,
the UI, or Qt.

Note on naming
--------------
The folder is called ``feature-engineering`` on disk (matching the
broader project convention) but is imported as ``feature_engineering``
because Python package names cannot contain hyphens.  Add the parent
directory to ``sys.path`` before importing, or run from the project root.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")


def extract_features(
    x: float,
    y: float,
    sdb: dict,
    weather_data: dict = None,
) -> dict:
    """
    Extract all spatial and viewshed features for a single grid point.

    Parameters
    ----------
    x, y : float
        Grid point projected coordinates in the fort's native CRS.
    sdb : dict
        Spatial database for the current fort.  Required keys:
        ``tree`` (cKDTree), ``coords`` (N×2 array), ``landcover``
        (1-D int array), ``elevation_polygon`` (1-D float array).
        Optional: ``elevation_raster``, ``elevation_transform``.
    weather_data : dict, optional
        Weather observations at the time of the visit.  Keys:
        ``temperature`` (°C), ``humidity`` (%),
        ``wind_speed`` (km/h), ``solar_radiation`` (W/m²),
        ``precipitation`` (mm).

    Returns
    -------
    dict
        Feature name → float value.  Column order is not guaranteed;
        callers should align to ``fcols`` from training.
    """
    from inference.viewshed import elevation_at, hybrid_viewshed

    pt = np.array([[x, y]])
    f  = {}

    _, idx_n = sdb["tree"].query(pt, k=1)
    obs_lc   = sdb["landcover"][idx_n[0]]
    obs_elev = elevation_at(x, y, sdb)

    # ── Local landcover one-hot ────────────────────────────────────────
    for code, name in [(1, "buildings"), (2, "roads"), (3, "agriculture"),
                       (4, "grass"), (6, "forest"), (7, "water"), (8, "bare")]:
        f[f"lc_{name}"] = float(obs_lc == code)

    # ── Local elevation context ────────────────────────────────────────
    _, nbr_i = sdb["tree"].query(pt, k=min(21, len(sdb["coords"])))
    nbr_e    = np.array([elevation_at(*sdb["coords"][i], sdb) for i in nbr_i[0][1:]])
    if len(nbr_e) > 0:
        f["elev_above_local_mean"] = obs_elev - nbr_e.mean()
        f["elev_above_local_min"]  = obs_elev - nbr_e.min()
        f["local_elev_range"]      = nbr_e.max() - nbr_e.min()
        f["local_elev_std"]        = nbr_e.std()
        f["elev_position_norm"]    = (
            (obs_elev - nbr_e.min()) / (nbr_e.max() - nbr_e.min() + 0.01)
        )
    else:
        for k in ["elev_above_local_mean", "elev_above_local_min",
                  "local_elev_range", "local_elev_std"]:
            f[k] = 0.0
        f["elev_position_norm"] = 0.5

    # ── Distance features per landcover class ─────────────────────────
    for lc_code, lc_name in [(7, "water"), (6, "forest"), (1, "buildings"),
                              (4, "grass"), (3, "agriculture"), (2, "roads")]:
        mask = sdb["landcover"] == lc_code
        if mask.any():
            d, _ = cKDTree(sdb["coords"][mask]).query(pt, k=1)
            f[f"dist_{lc_name}"]     = float(d[0])
            f[f"dist_{lc_name}_inv"] = 1.0 / (float(d[0]) + 1)
            f[f"dist_{lc_name}_log"] = float(np.log1p(d[0]))
        else:
            f[f"dist_{lc_name}"]     = 1000.0
            f[f"dist_{lc_name}_inv"] = 0.001
            f[f"dist_{lc_name}_log"] = float(np.log1p(1000))

    # ── Viewshed features ─────────────────────────────────────────────
    vs = hybrid_viewshed(x, y, obs_elev, sdb)
    for radius in [50, 100, 200]:
        vsr = vs[radius]
        if vsr["n_visible"] > 0:
            vi   = vsr["visible_idx"]
            vlc  = sdb["landcover"][vi]
            vele = np.array([elevation_at(*sdb["coords"][i], sdb) for i in vi])
            n    = len(vi)
            nc   = vsr["n_candidates"]
            f[f"vis_water_{radius}m"]       = float((vlc == 7).sum() / n)
            f[f"vis_forest_{radius}m"]      = float((vlc == 6).sum() / n)
            f[f"vis_grass_{radius}m"]       = float((vlc == 4).sum() / n)
            f[f"vis_buildings_{radius}m"]   = float((vlc == 1).sum() / n)
            f[f"vis_agriculture_{radius}m"] = float((vlc == 3).sum() / n)
            f[f"vis_bare_{radius}m"]        = float((vlc == 8).sum() / n)
            f[f"vis_elev_range_{radius}m"]  = float(vele.max() - vele.min())
            f[f"vis_diversity_{radius}m"]   = float(len(np.unique(vlc)))
            f[f"openness_{radius}m"]        = float(n / max(nc, 1))
        else:
            for k in ["water", "forest", "grass", "buildings", "agriculture", "bare"]:
                f[f"vis_{k}_{radius}m"] = 0.0
            f[f"vis_elev_range_{radius}m"] = 0.0
            f[f"vis_diversity_{radius}m"]  = 0.0
            f[f"openness_{radius}m"]       = 0.0

    # ── Composite landscape indices ────────────────────────────────────
    for r in [50, 100, 200]:
        nat = f[f"vis_water_{r}m"] + f[f"vis_forest_{r}m"] + f[f"vis_grass_{r}m"]
        blt = f[f"vis_buildings_{r}m"] + f[f"vis_bare_{r}m"]
        f[f"water_x_forest_{r}m"]   = f[f"vis_water_{r}m"] * f[f"vis_forest_{r}m"]
        f[f"enclosure_{r}m"]        = (1 - f[f"openness_{r}m"]) * f[f"vis_diversity_{r}m"]
        f[f"vista_{r}m"]            = (
            f[f"openness_{r}m"]
            * f["elev_above_local_mean"]
            * f[f"vis_elev_range_{r}m"]
        )
        f[f"water_prominence_{r}m"] = f[f"vis_water_{r}m"] * f["dist_water_inv"]
        f[f"forest_immersion_{r}m"] = f[f"vis_forest_{r}m"] * (1 - f[f"openness_{r}m"])
        f[f"nature_ratio_{r}m"]     = nat / (nat + blt + 0.01)

    # ── Cross-scale gradient features ─────────────────────────────────
    for k in ["water", "forest", "grass"]:
        f[f"{k}_gradient"] = f[f"vis_{k}_50m"] - f[f"vis_{k}_200m"]
    f["openness_gradient"]  = f["openness_50m"]      - f["openness_200m"]
    f["diversity_gradient"] = f["vis_diversity_50m"] - f["vis_diversity_200m"]

    # ── Optional weather × spatial interaction features ────────────────
    if weather_data is not None:
        temp  = weather_data.get("temperature",     15)
        hum   = weather_data.get("humidity",        70)
        wind  = weather_data.get("wind_speed",      10)
        solar = weather_data.get("solar_radiation", 300)
        f["w_temperature"]        = temp
        f["w_humidity"]           = hum
        f["w_wind_speed"]         = wind
        f["w_solar_radiation"]    = solar
        f["w_precipitation"]      = weather_data.get("precipitation", 0)
        f["w_thermal_stress"]     = abs(temp - 20)
        f["w_wind_chill"]         = temp - 0.5 * wind
        f["temp_x_water_prox"]    = temp  * f["dist_water_inv"]
        f["temp_x_forest_prox"]   = temp  * f["dist_forest_inv"]
        f["temp_x_openness"]      = temp  * f["openness_200m"]
        f["humidity_x_forest"]    = hum   * f["vis_forest_200m"]
        f["humidity_x_water"]     = hum   * f["vis_water_200m"]
        f["wind_x_openness"]      = wind  * f["openness_200m"]
        f["wind_x_shelter"]       = wind  * (1 - f["openness_200m"])
        f["solar_x_openness"]     = solar * f["openness_200m"]
        f["solar_x_forest_shade"] = solar * f["vis_forest_200m"]

    return f


def extract_batch(df_grid: pd.DataFrame, sdb: dict) -> pd.DataFrame:
    """
    Extract features for every row in *df_grid* sequentially.

    For parallelised extraction (recommended for baseline computation
    and large affected-cell sets) use
    ``inference.parallel.extract_batch_parallel`` instead.

    Parameters
    ----------
    df_grid : pd.DataFrame
        Must contain ``x``, ``y``, ``fort`` columns.  Optionally
        contains weather columns (``temperature``, ``humidity``,
        ``wind_speed``, ``solar_radiation``, ``precipitation``).
    sdb : dict
        Spatial database for the current fort.

    Returns
    -------
    pd.DataFrame
        One row per input point, one column per feature.
    """
    has_weather = "temperature" in df_grid.columns
    records     = []

    for _, row in df_grid.iterrows():
        wd = None
        if has_weather:
            t = row.get("temperature")
            if t is not None and not pd.isna(t):
                wd = {c: row.get(c) for c in
                      ["temperature", "humidity", "wind_speed",
                       "solar_radiation", "precipitation"]}
        feat         = extract_features(row["x"], row["y"], sdb, weather_data=wd)
        feat["fort"] = row["fort"]
        records.append(feat)

    return pd.DataFrame(records)