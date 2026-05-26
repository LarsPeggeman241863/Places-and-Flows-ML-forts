"""
Places & Flows — Landscape Arousal Inference Tool
==================================================
Interactive tool for simulating landcover and elevation modifications
and predicting their effect on physiological arousal along fort paths.

Loads pre-trained stacked ensemble models (XGBoost + RF + GB + meta).
Requires:
    cache/
        spatial_db_{fort}.pkl
        v10_1_features_test_{fort}.pkl
        v10_1_df_test_smoothed.pkl
    models_v10_1/
        ensemble_{fort}.pkl
        feature_cols.pkl
        results.pkl
    Landcover+Elevation+Geomorphon/
        {fort}_landcover_elevation_geomorphon.geojson
"""

import sys
import warnings
import pickle

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, RegularPolygon, Patch
from matplotlib.collections import PatchCollection
from scipy.spatial import cKDTree
from pathlib import Path
from shapely.geometry import box as shapely_box

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QPushButton, QLabel, QButtonGroup, QRadioButton, QFrame,
    QGroupBox, QSizePolicy, QComboBox, QSpinBox,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont

warnings.filterwarnings("ignore")

try:
    import rasterio
    from rasterio.transform import rowcol
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FORTS = ["Lier", "Roovere", "Sabina"]

EXPERIENCE_RADIUS = 50
VISUAL_RADIUS     = 200
EYE_HEIGHT        = 1.7
LOS_SAMPLES       = 4
HEX_SIZE          = 8
VIEWSHED_R_INFER  = 200

BASE  = Path(__file__).resolve().parent
CACHE = BASE / "cache"
SPATIAL = BASE / "Landcover+Elevation+Geomorphon"
MODEL_DIR = BASE / "models_v10_1"

FORT_FILES = {
    "Lier":    "Lier_landcover_elevation_geomorphon.geojson",
    "Roovere": "Roovere_landcover_elevation_geomorphon.geojson",
    "Sabina":  "Sabina_landcover_elevation_geomorphon.geojson",
}
FORT_CRS = {
    "Lier":    "EPSG:31370",
    "Roovere": "EPSG:28992",
    "Sabina":  "EPSG:28992",
}
LC_LABELS = {
    1: ("Buildings",   "#d9534f"),
    2: ("Roads",       "#888888"),
    3: ("Agriculture", "#c8e6c9"),
    4: ("Grass",       "#66bb6a"),
    6: ("Forest",      "#2e7d32"),
    7: ("Water",       "#42a5f5"),
    9: ("Other",       "#bdbdbd"),
}

DARK_BG  = "#1e1e2e"
PANEL_BG = "#2a2a3e"


# ---------------------------------------------------------------------------
# Elevation helpers
# ---------------------------------------------------------------------------

def _elevation_at(x: float, y: float, sdb: dict) -> float:
    """Return elevation at (x, y) using raster if available, else polygon KNN."""
    if sdb.get("elevation_raster") is not None:
        try:
            r, c = rowcol(sdb["elevation_transform"], x, y)
            shape = sdb["elevation_raster"].shape
            if 0 <= r < shape[0] and 0 <= c < shape[1]:
                v = float(sdb["elevation_raster"][r, c])
                if not np.isnan(v):
                    return v
        except Exception:
            pass
    _, idx = sdb["tree"].query([[x, y]], k=1)
    return float(sdb["elevation_polygon"][idx[0]])


# ---------------------------------------------------------------------------
# Viewshed
# ---------------------------------------------------------------------------

def hybrid_viewshed(obs_x: float, obs_y: float, obs_elev: float, sdb: dict) -> dict:
    """
    Compute hybrid viewshed from observer position.

    Within EXPERIENCE_RADIUS: all cells considered visible (experiential zone).
    Beyond EXPERIENCE_RADIUS: line-of-sight check up to VISUAL_RADIUS.

    Returns dict keyed by radius (50, 100, 200) with visible indices and counts.
    """
    pt    = np.array([[obs_x, obs_y]])
    obs_z = obs_elev + EYE_HEIGHT

    all_idx = np.array(sdb["tree"].query_ball_point(pt, r=VISUAL_RADIUS)[0])
    if len(all_idx) == 0:
        return {r: {"visible_idx": np.array([], dtype=int),
                    "n_candidates": 0, "n_visible": 0}
                for r in [50, 100, 200]}

    all_coords = sdb["coords"][all_idx]
    all_dists  = np.sqrt(
        (all_coords[:, 0] - obs_x) ** 2 + (all_coords[:, 1] - obs_y) ** 2
    )

    exp_mask = all_dists <= EXPERIENCE_RADIUS
    los_vis  = np.zeros(len(all_idx), dtype=bool)

    for i in np.where(all_dists > EXPERIENCE_RADIUS)[0]:
        tx, ty = all_coords[i]
        d      = all_dists[i]
        if d < 5:
            los_vis[i] = True
            continue
        tz      = _elevation_at(tx, ty, sdb)
        blocked = False
        for frac in np.linspace(0.15, 0.85, LOS_SAMPLES):
            sx = obs_x + frac * (tx - obs_x)
            sy = obs_y + frac * (ty - obs_y)
            se = _elevation_at(sx, sy, sdb)
            sl = obs_z + frac * (tz - obs_z)
            if se > sl:
                blocked = True
                break
        los_vis[i] = not blocked

    full_vis = exp_mask | los_vis
    results  = {}
    for radius in [50, 100, 200]:
        rm = all_dists <= radius
        rv = rm & full_vis
        results[radius] = {
            "visible_idx": all_idx[rv],
            "n_candidates": int(rm.sum()),
            "n_visible":    int(rv.sum()),
        }
    return results


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(x: float, y: float, sdb: dict, weather_data: dict = None) -> dict:
    """Extract all spatial and viewshed features for a single point."""
    pt = np.array([[x, y]])
    f  = {}

    _, idx_n = sdb["tree"].query(pt, k=1)
    obs_lc   = sdb["landcover"][idx_n[0]]
    obs_elev = _elevation_at(x, y, sdb)

    # Local landcover one-hot
    for code, name in [(1, "buildings"), (2, "roads"), (3, "agriculture"),
                       (4, "grass"), (6, "forest"), (7, "water"), (8, "bare")]:
        f[f"lc_{name}"] = float(obs_lc == code)

    # Local elevation context
    _, nbr_i = sdb["tree"].query(pt, k=min(21, len(sdb["coords"])))
    nbr_e    = np.array([_elevation_at(*sdb["coords"][i], sdb) for i in nbr_i[0][1:]])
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

    # Distance features per landcover class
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

    # Viewshed features
    vs = hybrid_viewshed(x, y, obs_elev, sdb)
    for radius in [50, 100, 200]:
        vsr = vs[radius]
        if vsr["n_visible"] > 0:
            vi   = vsr["visible_idx"]
            vlc  = sdb["landcover"][vi]
            vele = np.array([_elevation_at(*sdb["coords"][i], sdb) for i in vi])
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

    # Composite features
    for r in [50, 100, 200]:
        nat = f[f"vis_water_{r}m"] + f[f"vis_forest_{r}m"] + f[f"vis_grass_{r}m"]
        blt = f[f"vis_buildings_{r}m"] + f[f"vis_bare_{r}m"]
        f[f"water_x_forest_{r}m"]   = f[f"vis_water_{r}m"] * f[f"vis_forest_{r}m"]
        f[f"enclosure_{r}m"]        = (1 - f[f"openness_{r}m"]) * f[f"vis_diversity_{r}m"]
        f[f"vista_{r}m"]            = (f[f"openness_{r}m"]
                                       * f["elev_above_local_mean"]
                                       * f[f"vis_elev_range_{r}m"])
        f[f"water_prominence_{r}m"] = f[f"vis_water_{r}m"] * f["dist_water_inv"]
        f[f"forest_immersion_{r}m"] = f[f"vis_forest_{r}m"] * (1 - f[f"openness_{r}m"])
        f[f"nature_ratio_{r}m"]     = nat / (nat + blt + 0.01)

    # Gradients
    for k in ["water", "forest", "grass"]:
        f[f"{k}_gradient"] = f[f"vis_{k}_50m"] - f[f"vis_{k}_200m"]
    f["openness_gradient"]  = f["openness_50m"]      - f["openness_200m"]
    f["diversity_gradient"] = f["vis_diversity_50m"] - f["vis_diversity_200m"]

    # Optional weather features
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


# ---------------------------------------------------------------------------
# Geometry overlay
# ---------------------------------------------------------------------------

def apply_overlay(gdf_base: gpd.GeoDataFrame, boxes: list, fort_crs: str) -> gpd.GeoDataFrame:
    """
    Intersect modification boxes with existing polygons and reassign
    landcover class and elevation within each intersection.

    Parameters
    ----------
    gdf_base  : base GeoDataFrame
    boxes     : list of (x0, y0, x1, y1, lc_code, elev_offset)
    fort_crs  : CRS string (kept for api compatibility)

    Returns
    -------
    New GeoDataFrame with split polygons reflecting all modifications.
    """
    gdf = gdf_base.copy()

    for x0, y0, x1, y1, lc_code, elev_offset in boxes:
        box_geom        = shapely_box(x0, y0, x1, y1)
        intersects_mask = gdf.geometry.intersects(box_geom)
        if not intersects_mask.any():
            continue

        new_rows = []
        drop_idx = []

        for idx in gdf[intersects_mask].index:
            orig_geom = gdf.loc[idx, "geometry"]
            orig_elev = gdf.loc[idx, "elevation_mean"]
            inside    = orig_geom.intersection(box_geom)
            outside   = orig_geom.difference(box_geom)
            drop_idx.append(idx)

            if not inside.is_empty and inside.area > 0.1:
                row_in = gdf.loc[idx].copy()
                row_in["geometry"]        = inside
                row_in["landcover_class"] = lc_code
                row_in["elevation_mean"]  = orig_elev + elev_offset
                new_rows.append(row_in)

            if not outside.is_empty and outside.area > 0.1:
                row_out = gdf.loc[idx].copy()
                row_out["geometry"] = outside
                new_rows.append(row_out)

        gdf = gdf.drop(index=drop_idx)
        if new_rows:
            gdf = pd.concat(
                [gdf, gpd.GeoDataFrame(new_rows, crs=gdf.crs)],
                ignore_index=True,
            )

    gdf["centroid_x"] = gdf.geometry.centroid.x
    gdf["centroid_y"] = gdf.geometry.centroid.y
    return gdf


def build_spatial_db(gdf: gpd.GeoDataFrame, sdb_base: dict) -> dict:
    """Rebuild spatial database arrays and KD-tree from a (modified) GeoDataFrame."""
    sdb = dict(sdb_base)
    sdb["landcover"]         = gdf["landcover_class"].values
    sdb["elevation_polygon"] = gdf["elevation_mean"].values
    cx = gdf["centroid_x"].values
    cy = gdf["centroid_y"].values
    sdb["coords"] = np.column_stack([cx, cy])
    sdb["tree"]   = cKDTree(sdb["coords"])
    return sdb


# ---------------------------------------------------------------------------
# Batch inference helpers
# ---------------------------------------------------------------------------

def extract_batch(df_grid: pd.DataFrame, sdb: dict) -> pd.DataFrame:
    """Extract features for all points in df_grid."""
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


def predict(feats_df: pd.DataFrame, models: dict, fcols: list) -> np.ndarray:
    """Run stacked ensemble prediction."""
    X = pd.DataFrame(
        {c: feats_df[c] if c in feats_df.columns else 0.0 for c in fcols}
    )
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    meta = np.column_stack([
        models["xgb"].predict(X.values),
        models["rf"].predict(X.values),
        models["gb"].predict(X.values),
    ])
    return models["meta"].predict(meta)


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

class InferenceWorker(QThread):
    finished = pyqtSignal(np.ndarray)
    progress = pyqtSignal(str)

    def __init__(self, df_paths, sdb_mod, baseline_preds, boxes, models, fcols):
        super().__init__()
        self.df_paths       = df_paths
        self.sdb_mod        = sdb_mod
        self.baseline_preds = baseline_preds
        self.boxes          = boxes
        self.models         = models
        self.fcols          = fcols

    def run(self):
        path_xy  = self.df_paths[["x", "y"]].values
        affected = np.zeros(len(self.df_paths), dtype=bool)

        for x0, y0, x1, y1, _, _ in self.boxes:
            cx, cy    = (x0 + x1) / 2, (y0 + y1) / 2
            dists     = np.sqrt((path_xy[:, 0] - cx) ** 2 + (path_xy[:, 1] - cy) ** 2)
            half_diag = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2) / 2
            affected |= dists < (VIEWSHED_R_INFER + half_diag)

        n_affected = int(affected.sum())
        n_total    = len(self.df_paths)
        self.progress.emit(f"Recomputing {n_affected:,} / {n_total:,} cells…")

        new_preds = self.baseline_preds.copy()
        if n_affected:
            feats = extract_batch(
                self.df_paths[affected].reset_index(drop=True), self.sdb_mod
            )
            new_preds[affected] = predict(feats, self.models, self.fcols)

        self.finished.emit(new_preds)


# ---------------------------------------------------------------------------
# Prediction panel widget
# ---------------------------------------------------------------------------

class PredPanel(QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title  = title
        self.fig    = Figure(facecolor=DARK_BG)
        self.ax     = self.fig.add_axes([0.08, 0.10, 0.78, 0.82])
        self.cax    = self.fig.add_axes([0.89, 0.10, 0.03, 0.82])
        self.ax.set_facecolor(PANEL_BG)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)

    def _apply_style(self):
        self.ax.tick_params(colors="white", labelsize=7)
        self.ax.set_xlabel("Easting",  color="white", fontsize=8)
        self.ax.set_ylabel("Northing", color="white", fontsize=8)
        for sp in self.ax.spines.values():
            sp.set_edgecolor("#555577")

    def draw(self, df: pd.DataFrame, preds: np.ndarray, base_preds: np.ndarray,
             subtitle: str = "", gdf_underlay: gpd.GeoDataFrame = None):
        self.ax.cla()
        self.cax.cla()
        self.ax.set_facecolor(PANEL_BG)
        self._apply_style()

        data_min = min(np.percentile(base_preds, 2), np.percentile(preds, 2))
        data_max = max(np.percentile(base_preds, 98), np.percentile(preds, 98))
        margin   = (data_max - data_min) * 0.05
        vmin, vmax = data_min - margin, data_max + margin

        if gdf_underlay is not None:
            for code, (_, color) in LC_LABELS.items():
                sub = gdf_underlay[gdf_underlay["landcover_class"] == code]
                if not sub.empty:
                    sub.plot(ax=self.ax, color=color, edgecolor="#00000022",
                             linewidth=0.3, alpha=0.3, zorder=1)

        patches, colors = [], []
        for xx, yy, v in zip(df["x"], df["y"], preds):
            patches.append(RegularPolygon((xx, yy), 6, radius=HEX_SIZE, orientation=0))
            colors.append(v)
        col = PatchCollection(patches, cmap="RdYlGn_r", alpha=0.85, edgecolors="none")
        col.set_array(np.array(colors))
        col.set_clim(vmin, vmax)
        col.set_zorder(2)
        self.ax.add_collection(col)

        pad = 80
        self.ax.set_xlim(df["x"].min() - pad, df["x"].max() + pad)
        self.ax.set_ylim(df["y"].min() - pad, df["y"].max() + pad)
        self.ax.set_aspect("equal")

        delta   = preds.mean() - base_preds.mean()
        delta_p = delta / (abs(base_preds.mean()) + 1e-9) * 100
        title   = (
            f"{self.title}\n"
            f"μ={preds.mean():.4f}  Δ{delta:+.4f} ({delta_p:+.1f}%)"
            + (f"  [{subtitle}]" if subtitle else "")
        )
        self.ax.set_title(title, color="white", fontsize=9, fontweight="bold")

        cb = self.fig.colorbar(col, cax=self.cax)
        cb.set_label("Phasic Z", color="white", fontsize=8)
        cb.ax.yaxis.set_tick_params(color="white", labelsize=7)
        plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")
        self.canvas.draw_idle()


# ---------------------------------------------------------------------------
# Main application window
# ---------------------------------------------------------------------------

class App(QMainWindow):
    def __init__(self, all_models: dict, fcols: list, spatial_dbs: dict,
                 gdfs_base: dict, test_dfs: dict, results: dict):
        super().__init__()
        self.all_models  = all_models
        self.fcols       = fcols
        self.spatial_dbs = spatial_dbs
        self.gdfs_base   = gdfs_base
        self.test_dfs    = test_dfs
        self.results     = results

        self.fort        = FORTS[0]
        self.selected_lc = 6
        self.elev_offset = 0
        self.boxes: list = []
        self.press_xy    = None
        self.rect_patch  = None
        self.worker      = None

        self._build_ui()
        self._load_fort(self.fort)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        self.setWindowTitle("Places & Flows — Landscape Arousal Inference")
        self.setMinimumSize(1700, 820)
        self.setStyleSheet(f"background:{DARK_BG}; color:white;")

        root   = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setSpacing(6)
        layout.setContentsMargins(6, 6, 6, 6)

        self.fig_lc    = Figure(facecolor=DARK_BG)
        self.ax_lc     = self.fig_lc.add_subplot(111)
        self.canvas_lc = FigureCanvas(self.fig_lc)
        self.canvas_lc.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.canvas_lc.mpl_connect("button_press_event",   self._on_press)
        self.canvas_lc.mpl_connect("motion_notify_event",  self._on_motion)
        self.canvas_lc.mpl_connect("button_release_event", self._on_release)

        self.panel_base = PredPanel("Baseline Arousal")
        self.panel_mod  = PredPanel("Modified Arousal")

        layout.addWidget(self.canvas_lc, stretch=4)
        layout.addLayout(self._build_sidebar(), stretch=0)
        layout.addWidget(self.panel_base, stretch=3)
        layout.addWidget(self.panel_mod,  stretch=3)

    def _build_sidebar(self) -> QVBoxLayout:
        v = QVBoxLayout()
        v.setSpacing(6)

        title = QLabel("Places & Flows\nArousal Inference")
        title.setFont(QFont("Arial", 11, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(title)

        # Fort selector
        fg = QGroupBox("Fort")
        fg.setStyleSheet(self._group_style())
        fv = QVBoxLayout(fg)
        self.fort_combo = QComboBox()
        self.fort_combo.addItems(FORTS)
        self.fort_combo.setStyleSheet(
            "background:#2a2a3e;color:white;border:1px solid #555577;padding:3px;"
        )
        self.fort_combo.currentTextChanged.connect(self._on_fort_changed)
        fv.addWidget(self.fort_combo)
        v.addWidget(fg)

        # Landcover selector
        lg = QGroupBox("Landcover Type")
        lg.setStyleSheet(self._group_style())
        lv = QVBoxLayout(lg)
        self.lc_group = QButtonGroup()
        for code, (name, _) in LC_LABELS.items():
            rb = QRadioButton(name)
            rb.setStyleSheet("color:white;")
            rb.setProperty("lc", code)
            if code == self.selected_lc:
                rb.setChecked(True)
            self.lc_group.addButton(rb)
            lv.addWidget(rb)
        self.lc_group.buttonClicked.connect(
            lambda b: setattr(self, "selected_lc", b.property("lc"))
        )
        v.addWidget(lg)

        # Elevation offset
        eg = QGroupBox("Elevation Offset (m)")
        eg.setStyleSheet(self._group_style())
        ev = QVBoxLayout(eg)
        self.elev_spin = QSpinBox()
        self.elev_spin.setRange(-10, 30)
        self.elev_spin.setValue(0)
        self.elev_spin.setSuffix(" m")
        self.elev_spin.setStyleSheet(
            "background:#2a2a3e;color:white;border:1px solid #555577;padding:3px;"
        )
        self.elev_spin.valueChanged.connect(lambda val: setattr(self, "elev_offset", val))
        ev.addWidget(self.elev_spin)
        hint = QLabel("0 m = flat  ·  +10 m = tower  ·  −3 m = excavation")
        hint.setStyleSheet("color:#8888aa;font-size:9px;")
        hint.setWordWrap(True)
        ev.addWidget(hint)
        v.addWidget(eg)

        # Action buttons
        for label, slot, bg in [
            ("▶  Apply",     self._apply, "#2e7d32"),
            ("↺  Clear All", self._reset, "#c62828"),
        ]:
            btn = QPushButton(label)
            btn.setFixedHeight(36)
            btn.setStyleSheet(
                f"background:{bg};color:white;border-radius:5px;"
                f"font-weight:bold;font-size:11px;"
            )
            btn.clicked.connect(slot)
            v.addWidget(btn)
            if "Apply" in label:
                self.btn_apply = btn

        self.lbl_boxes = QLabel("Modifications: 0")
        self.lbl_boxes.setStyleSheet("color:#aaaacc;font-size:10px;")
        v.addWidget(self.lbl_boxes)

        # Stats panel
        sf = QFrame()
        sf.setStyleSheet(
            f"background:{PANEL_BG};border:1px solid #555577;border-radius:4px;"
        )
        sv = QVBoxLayout(sf)
        self.lbl_base   = QLabel("Baseline μ: —")
        self.lbl_mod    = QLabel("Modified μ: —")
        self.lbl_d      = QLabel("Δ: —")
        self.lbl_status = QLabel("Initialising…")
        for lbl in [self.lbl_base, self.lbl_mod, self.lbl_d, self.lbl_status]:
            lbl.setStyleSheet("color:#ccccff;font-size:10px;")
            lbl.setWordWrap(True)
            sv.addWidget(lbl)
        v.addWidget(sf)
        v.addStretch()
        return v

    @staticmethod
    def _group_style() -> str:
        return (
            "QGroupBox{color:white;border:1px solid #555577;"
            "border-radius:4px;margin-top:6px;}"
            "QGroupBox::title{subcontrol-origin:margin;left:8px;}"
        )

    # ------------------------------------------------------------------
    # Fort loading
    # ------------------------------------------------------------------

    def _load_fort(self, fort: str):
        self.lbl_status.setText(f"Loading {fort}…")
        QApplication.processEvents()

        self.fort     = fort
        self.df_paths = self.test_dfs[fort].copy().reset_index(drop=True)
        self.sdb_base = self.spatial_dbs[fort]
        self.gdf_base = self.gdfs_base[fort]
        self.gdf_cur  = self.gdf_base.copy()
        self.boxes    = []

        base_feats      = extract_batch(self.df_paths, self.sdb_base)
        self.base_preds = predict(base_feats, self.all_models[fort], self.fcols)
        self.mod_preds  = self.base_preds.copy()

        self._draw_landcover()
        self.panel_base.draw(self.df_paths, self.base_preds,
                             self.base_preds, "Baseline",
                             gdf_underlay=self.gdf_base)
        self.panel_mod.draw(self.df_paths, self.base_preds,
                            self.base_preds, "No modification",
                            gdf_underlay=self.gdf_base)
        self._update_stats(self.base_preds)
        self.lbl_status.setText("Ready — draw a box to modify the landscape")
        self.lbl_boxes.setText("Modifications: 0")

    def _on_fort_changed(self, fort: str):
        if fort != self.fort:
            self._load_fort(fort)

    # ------------------------------------------------------------------
    # Landcover map
    # ------------------------------------------------------------------

    def _draw_landcover(self):
        ax = self.ax_lc
        ax.cla()
        ax.set_facecolor(PANEL_BG)

        for code, (_, color) in LC_LABELS.items():
            sub = self.gdf_cur[self.gdf_cur["landcover_class"] == code]
            if not sub.empty:
                sub.plot(ax=ax, color=color, edgecolor="none", alpha=0.85)

        for x0, y0, x1, y1, lc, elev_off in self.boxes:
            color = LC_LABELS.get(lc, ("?", "#999"))[1]
            ax.add_patch(Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                lw=2, edgecolor="white", linestyle="--",
                facecolor=color, alpha=0.4,
            ))
            label = LC_LABELS.get(lc, ("?",))[0]
            if elev_off != 0:
                label += f"\n{elev_off:+d}m"
            ax.text(
                (x0 + x1) / 2, (y0 + y1) / 2, label,
                color="white", fontsize=7, ha="center", va="center",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#00000099"),
            )

        ax.set_title(
            f"{self.fort} — Landcover  (draw a box to simulate changes)",
            color="white", fontsize=10, fontweight="bold",
        )
        ax.set_xlabel("Easting (m)",  color="white", fontsize=8)
        ax.set_ylabel("Northing (m)", color="white", fontsize=8)
        ax.tick_params(colors="white", labelsize=7)
        handles = [Patch(color=v[1], label=v[0]) for v in LC_LABELS.values()]
        ax.legend(handles=handles, fontsize=7, loc="lower left",
                  facecolor="#1e1e2e", edgecolor="#555577", labelcolor="white")
        self.fig_lc.tight_layout()
        self.canvas_lc.draw()

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def _update_stats(self, preds: np.ndarray):
        b = self.base_preds.mean()
        m = preds.mean()
        d = m - b
        self.lbl_base.setText(f"Baseline μ: {b:.4f}")
        self.lbl_mod.setText( f"Modified μ: {m:.4f}")
        self.lbl_d.setText(   f"Δ: {d:+.4f}  ({d / (b + 1e-9) * 100:+.1f}%)")

    # ------------------------------------------------------------------
    # Mouse interaction
    # ------------------------------------------------------------------

    def _on_press(self, event):
        if event.inaxes != self.ax_lc or event.button != 1:
            return
        self.press_xy = (event.xdata, event.ydata)

    def _on_motion(self, event):
        if not self.press_xy or event.inaxes != self.ax_lc:
            return
        x0, y0 = self.press_xy
        x1, y1 = event.xdata, event.ydata
        if self.rect_patch:
            self.rect_patch.remove()
        color = LC_LABELS.get(self.selected_lc, ("?", "#999"))[1]
        self.rect_patch = self.ax_lc.add_patch(Rectangle(
            (min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0),
            lw=1.5, edgecolor="white", linestyle="--",
            facecolor=color, alpha=0.35,
        ))
        self.canvas_lc.draw_idle()

    def _on_release(self, event):
        if not self.press_xy or event.inaxes != self.ax_lc or event.button != 1:
            return
        x0, y0 = self.press_xy
        x1, y1 = event.xdata, event.ydata
        self.press_xy   = None
        self.rect_patch = None
        if abs(x1 - x0) < 5 or abs(y1 - y0) < 5:
            return
        box = (
            min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1),
            self.selected_lc, self.elev_offset,
        )
        self.boxes.append(box)
        lc_name = LC_LABELS.get(self.selected_lc, ("?",))[0]
        self.lbl_boxes.setText(f"Modifications: {len(self.boxes)}")
        self.lbl_status.setText(
            f"Box {len(self.boxes)}: {lc_name} {self.elev_offset:+d}m — "
            f"press Apply or draw another"
        )
        self._draw_landcover()

    # ------------------------------------------------------------------
    # Apply / Reset
    # ------------------------------------------------------------------

    def _apply(self):
        if not self.boxes:
            self.lbl_status.setText("Draw a box on the map before applying.")
            return
        if self.worker and self.worker.isRunning():
            return

        self.lbl_status.setText("Applying geometry overlay…")
        QApplication.processEvents()

        gdf_mod      = apply_overlay(self.gdf_base, self.boxes, FORT_CRS[self.fort])
        self.gdf_cur = gdf_mod
        sdb_mod      = build_spatial_db(gdf_mod, self.sdb_base)

        mod_names = ", ".join(dict.fromkeys(
            (f"{LC_LABELS.get(b[4], ('?',))[0]} {b[5]:+d}m" if b[5] != 0
             else LC_LABELS.get(b[4], ("?",))[0])
            for b in self.boxes
        ))
        self.lbl_status.setText(
            f"Running inference — {len(self.boxes)} box(es): {mod_names}…"
        )
        self.btn_apply.setEnabled(False)
        self._draw_landcover()

        self.worker = InferenceWorker(
            self.df_paths, sdb_mod, self.base_preds,
            self.boxes, self.all_models[self.fort], self.fcols,
        )
        self.worker.progress.connect(self.lbl_status.setText)
        self.worker.finished.connect(self._on_inference_done)
        self.worker.start()

    def _on_inference_done(self, preds: np.ndarray):
        self.mod_preds = preds
        mod_names = ", ".join(dict.fromkeys(
            (f"{LC_LABELS.get(b[4], ('?',))[0]} {b[5]:+d}m" if b[5] != 0
             else LC_LABELS.get(b[4], ("?",))[0])
            for b in self.boxes
        ))
        self.panel_mod.draw(self.df_paths, preds, self.base_preds,
                            mod_names, gdf_underlay=self.gdf_cur)
        self._update_stats(preds)
        self.lbl_status.setText("Done — draw another box or clear all modifications.")
        self.btn_apply.setEnabled(True)

    def _reset(self):
        self.boxes     = []
        self.gdf_cur   = self.gdf_base.copy()
        self.mod_preds = self.base_preds.copy()
        self._draw_landcover()
        self.panel_mod.draw(self.df_paths, self.base_preds,
                            self.base_preds, "No modification",
                            gdf_underlay=self.gdf_base)
        self._update_stats(self.base_preds)
        self.lbl_status.setText("All modifications cleared.")
        self.lbl_boxes.setText("Modifications: 0")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _rebuild_smoothed_test(cache_dir: Path) -> None:
    """Rebuild v10_1_df_test_smoothed.pkl from per-fort feature_engineering caches if missing."""
    frames = []
    for fort in FORTS:
        with open(cache_dir / f"v10_1_features_test_{fort}.pkl", "rb") as f:
            frames.append(pickle.load(f))
    df_test = pd.concat(frames, ignore_index=True)
    df_test["arousal_original"] = df_test["arousal"].copy()

    for fort in FORTS:
        mask     = df_test["fort"] == fort
        coords   = df_test.loc[mask, ["x", "y"]].values
        vals     = df_test.loc[mask, "arousal"].values
        tree     = cKDTree(coords)
        smoothed = np.array([
            vals[tree.query_ball_point(coords[i], r=15)].mean()
            for i in range(len(coords))
        ])
        df_test.loc[mask, "arousal"] = smoothed

    with open(cache_dir / "v10_1_df_test_smoothed.pkl", "wb") as f:
        pickle.dump(df_test, f)


def main():
    # Load models
    all_models: dict = {}
    for fort in FORTS:
        path = MODEL_DIR / f"ensemble_{fort}.pkl"
        if not path.exists():
            sys.exit(f"Model not found: {path}\nRun the training pipeline first.")
        with open(path, "rb") as f:
            all_models[fort] = pickle.load(f)

    with open(MODEL_DIR / "feature_cols.pkl", "rb") as f:
        fcols: list = pickle.load(f)
    with open(MODEL_DIR / "results.pkl", "rb") as f:
        results: dict = pickle.load(f)

    # Load spatial databases
    spatial_dbs: dict = {}
    for fort in FORTS:
        with open(CACHE / f"spatial_db_{fort}.pkl", "rb") as f:
            spatial_dbs[fort] = pickle.load(f)

    # Rebuild smoothed test data if absent
    smoothed_path = CACHE / "v10_1_df_test_smoothed.pkl"
    if not smoothed_path.exists():
        _rebuild_smoothed_test(CACHE)

    with open(smoothed_path, "rb") as f:
        df_test_sm: pd.DataFrame = pickle.load(f)

    test_dfs: dict = {
        fort: df_test_sm[df_test_sm["fort"] == fort].copy()
        for fort in FORTS
    }

    # Load polygon data
    gdfs_base: dict = {}
    for fort in FORTS:
        gdf = gpd.read_file(SPATIAL / FORT_FILES[fort]).to_crs(FORT_CRS[fort])
        gdf["centroid_x"] = gdf.geometry.centroid.x
        gdf["centroid_y"] = gdf.geometry.centroid.y
        gdfs_base[fort]   = gdf

    app = QApplication.instance() or QApplication(sys.argv)
    win = App(all_models, fcols, spatial_dbs, gdfs_base, test_dfs, results)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()