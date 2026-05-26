"""
app_window.py — Places & Flows
================================
Main application window (QMainWindow) and all Qt UI logic.
"""

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Patch
from shapely.geometry import Point
from shapely.ops import unary_union

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QPushButton, QLabel, QButtonGroup, QRadioButton, QFrame,
    QGroupBox, QSizePolicy, QComboBox, QSpinBox, QApplication,
    QScrollArea,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont

from config import FORTS, FORT_CRS, LC_LABELS
from theme import (
    DARK_BG, PANEL_BG,
    ACCENT_GREEN, ACCENT_RED,
    group_box_style, combo_style, spinbox_style,
    action_button_style, stat_frame_style,
    label_style, muted_label_style,
)
from panels import PredPanel
from api import FortService, FortData, InferenceService, compute_baseline, build_modified_db, apply_overlay

# Sidebar fixed width — prevents layout reflow when status frame changes colour
SIDEBAR_WIDTH = 240


# ---------------------------------------------------------------------------
# Baseline worker
# ---------------------------------------------------------------------------

class BaselineWorker(QThread):
    finished = pyqtSignal(np.ndarray)

    def __init__(self, data: FortData, fcols: list):
        super().__init__()
        self.data  = data
        self.fcols = fcols

    def run(self):
        preds = compute_baseline(
            self.data.df_paths, self.data.spatial_db,
            self.data.models, self.fcols,
        )
        self.data.base_preds = preds
        self.finished.emit(preds)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class App(QMainWindow):
    """
    Main window for the Places & Flows Landscape Arousal Inference Tool.

    State
    -----
    edits : list of dict
        Each committed stroke: {geometry, landcover_class, elev_offset, radius}.
        New edits are applied *incrementally* on top of gdf_cur — we never
        replay all edits from scratch on gdf_base.
    _dissolved_cache : GeoDataFrame or None
        Cached result of gdf_cur.dissolve().  Invalidated only when gdf_cur
        changes (on release or reset), not on every draw call.
    _bg_cache : bitmap or None
        Matplotlib blit snapshot of the base layer.  Only updated by
        _draw_landcover_full().  Used by _blit_circle() for zero-cost
        drag rendering.
    _live_patches : list
        Circle patches added during the current drag.  Cleared on both
        release and full redraw so stale artists never accumulate.
    """

    def __init__(self, manager: FortService):
        super().__init__()
        self.manager = manager  # FortService instance
        self.fcols   = manager.fcols

        self.fort:          str   = FORTS[0]
        self.selected_lc:   int   = 6
        self.elev_offset:   int   = 0
        self.brush_radius:  int   = 30
        self.edits:         list  = []
        self._press_xy            = None
        self._bg_cache            = None
        self._live_patches: list  = []
        self._dissolved_cache     = None   # cached dissolve of gdf_cur
        self.worker               = None
        self._baseline_worker     = None

        self.base_preds: np.ndarray = np.array([])
        self.mod_preds:  np.ndarray = np.array([])

        self._build_ui()
        self._load_fort(self.fort)

    # ==================================================================
    # UI construction
    # ==================================================================

    def _build_ui(self):
        self.setWindowTitle("Places & Flows — Landscape Arousal Inference")
        self.setMinimumSize(1400, 820)
        self.setStyleSheet(f"background:{DARK_BG}; color:white;")

        root   = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setSpacing(6)
        layout.setContentsMargins(6, 6, 6, 6)

        # Landcover canvas
        self.fig_lc    = Figure(facecolor=DARK_BG)
        self.ax_lc     = self.fig_lc.add_subplot(111)
        self.fig_lc.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.08)
        self.canvas_lc = FigureCanvas(self.fig_lc)
        self.canvas_lc.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas_lc.mpl_connect("button_press_event",   self._on_press)
        self.canvas_lc.mpl_connect("motion_notify_event",  self._on_motion)
        self.canvas_lc.mpl_connect("button_release_event", self._on_release)
        self.canvas_lc.mpl_connect("resize_event",         self._on_canvas_resize)

        self.panel_base = PredPanel("Baseline Arousal")
        self.panel_mod  = PredPanel("Modified Arousal")

        # Sidebar wrapped in a fixed-width widget so layout never reflows
        sidebar_widget = QWidget()
        sidebar_widget.setFixedWidth(SIDEBAR_WIDTH)
        sidebar_inner = self._build_sidebar()
        sidebar_widget.setLayout(sidebar_inner)

        # Wrap in scroll area so it survives small screens
        scroll = QScrollArea()
        scroll.setWidget(sidebar_widget)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(SIDEBAR_WIDTH + 2)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("border:none; background:transparent;")

        layout.addWidget(self.canvas_lc, stretch=4)
        layout.addWidget(scroll,         stretch=0)
        layout.addWidget(self.panel_base, stretch=3)
        layout.addWidget(self.panel_mod,  stretch=3)

    def _build_sidebar(self) -> QVBoxLayout:
        v = QVBoxLayout()
        v.setSpacing(8)
        v.setContentsMargins(4, 4, 4, 4)

        title = QLabel("Places & Flows\nArousal Inference")
        title.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(title)

        # Fort selector
        fg = QGroupBox("Fort")
        fg.setStyleSheet(group_box_style())
        fv = QVBoxLayout(fg)
        self.fort_combo = QComboBox()
        self.fort_combo.addItems(FORTS)
        self.fort_combo.setStyleSheet(combo_style())
        self.fort_combo.currentTextChanged.connect(self._on_fort_changed)
        fv.addWidget(self.fort_combo)
        v.addWidget(fg)

        # Landcover type
        lg = QGroupBox("Landcover Type")
        lg.setStyleSheet(group_box_style())
        lv = QVBoxLayout(lg)
        lv.setSpacing(3)
        self.lc_group = QButtonGroup()
        for code, (name, color) in LC_LABELS.items():
            row = QHBoxLayout()
            row.setSpacing(5)
            swatch = QLabel()
            swatch.setFixedSize(12, 12)
            swatch.setStyleSheet(
                f"background:{color}; border:1px solid #ffffff44; border-radius:2px;"
            )
            row.addWidget(swatch)
            rb = QRadioButton(name)
            rb.setStyleSheet(
                "QRadioButton{color:white;font-size:11px;}"
                "QRadioButton::indicator{width:12px;height:12px;}"
            )
            rb.setProperty("lc", code)
            if code == self.selected_lc:
                rb.setChecked(True)
            self.lc_group.addButton(rb)
            row.addWidget(rb)
            row.addStretch()
            lv.addLayout(row)
        self.lc_group.buttonClicked.connect(
            lambda b: setattr(self, "selected_lc", b.property("lc"))
        )
        v.addWidget(lg)

        # Brush size
        bg = QGroupBox("Brush Size (m)")
        bg.setStyleSheet(group_box_style())
        bv = QVBoxLayout(bg)
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(5, 200)
        self.brush_spin.setValue(self.brush_radius)
        self.brush_spin.setSuffix(" m")
        self.brush_spin.setStyleSheet(spinbox_style())
        self.brush_spin.valueChanged.connect(self._on_brush_size_changed)
        bv.addWidget(self.brush_spin)
        v.addWidget(bg)

        # Elevation offset
        eg = QGroupBox("Elevation Offset (m)")
        eg.setStyleSheet(group_box_style())
        ev = QVBoxLayout(eg)
        self.elev_spin = QSpinBox()
        self.elev_spin.setRange(-10, 30)
        self.elev_spin.setValue(0)
        self.elev_spin.setSuffix(" m")
        self.elev_spin.setStyleSheet(spinbox_style())
        self.elev_spin.valueChanged.connect(lambda val: setattr(self, "elev_offset", val))
        ev.addWidget(self.elev_spin)
        hint = QLabel("0 m = flat  ·  +10 m = tower  ·  −3 m = trench")
        hint.setStyleSheet(muted_label_style())
        hint.setWordWrap(True)
        ev.addWidget(hint)
        v.addWidget(eg)

        # Buttons
        self.btn_apply = QPushButton("▶  Apply")
        self.btn_apply.setFixedHeight(38)
        self.btn_apply.setStyleSheet(action_button_style(ACCENT_GREEN))
        self.btn_apply.clicked.connect(self._apply)
        v.addWidget(self.btn_apply)

        btn_reset = QPushButton("↺  Clear All")
        btn_reset.setFixedHeight(38)
        btn_reset.setStyleSheet(action_button_style(ACCENT_RED))
        btn_reset.clicked.connect(self._reset)
        v.addWidget(btn_reset)

        # Stroke counter
        mod_frame = QFrame()
        mod_frame.setStyleSheet(
            f"background:{PANEL_BG}; border:1px solid #555577; border-radius:6px;"
        )
        ml = QVBoxLayout(mod_frame)
        ml.setContentsMargins(8, 6, 8, 6)
        ml.setSpacing(2)
        mt = QLabel("BRUSH STROKES")
        mt.setStyleSheet(
            "color:#8888aa; font-size:8px; font-weight:bold; letter-spacing:1px;"
            "border:none; background:transparent;"
        )
        mt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ml.addWidget(mt)
        self.lbl_boxes = QLabel("0")
        self.lbl_boxes.setFont(QFont("Arial", 26, QFont.Weight.Bold))
        self.lbl_boxes.setStyleSheet("color:white; border:none; background:transparent;")
        self.lbl_boxes.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ml.addWidget(self.lbl_boxes)
        v.addWidget(mod_frame)

        # Stats
        sf = QFrame()
        sf.setStyleSheet(stat_frame_style())
        sv = QVBoxLayout(sf)
        sv.setContentsMargins(8, 6, 8, 6)
        sv.setSpacing(3)
        self.lbl_base = QLabel("Baseline μ: —")
        self.lbl_mod  = QLabel("Modified μ: —")
        self.lbl_d    = QLabel("Δ: —")
        for lbl in [self.lbl_base, self.lbl_mod, self.lbl_d]:
            lbl.setStyleSheet(
                "color:#ccccff; font-size:10px; border:none; background:transparent;"
            )
            lbl.setWordWrap(True)
            sv.addWidget(lbl)
        v.addWidget(sf)

        # Status / busy indicator — stylesheet changes colour only, NOT size
        self.status_frame = QFrame()
        self.status_frame.setFixedHeight(70)   # fixed height stops reflow
        self.status_frame.setStyleSheet(
            f"background:{PANEL_BG}; border:1px solid #555577; border-radius:6px;"
        )
        sl = QVBoxLayout(self.status_frame)
        sl.setContentsMargins(8, 6, 8, 6)
        self.lbl_status = QLabel("Initialising…")
        self.lbl_status.setStyleSheet(
            "color:#ccccff; font-size:10px; border:none; background:transparent;"
        )
        self.lbl_status.setWordWrap(True)
        sl.addWidget(self.lbl_status)
        v.addWidget(self.status_frame)

        v.addStretch()
        return v

    # ==================================================================
    # Fort loading
    # ==================================================================

    def _load_fort(self, fort: str):
        self._set_controls_enabled(False)
        self.lbl_status.setText(f"Loading {fort}…")
        QApplication.processEvents()

        self.fort     = fort
        data          = self.manager.get_fort_data(fort)
        self.df_paths = data.df_paths.copy().reset_index(drop=True)
        self.sdb_base = data.spatial_db
        self.gdf_base = data.gdf
        self.gdf_cur  = self.gdf_base.copy()
        self.models   = data.models

        # Reset all edit / draw state
        self.edits             = []
        self._press_xy         = None
        self._bg_cache         = None
        self._live_patches     = []
        self._dissolved_cache  = None

        self._draw_landcover_full()
        self.lbl_boxes.setText("0")

        if data.base_preds is not None:
            self._on_baseline_ready(data.base_preds)
        else:
            self.lbl_status.setText(f"Computing baseline for {fort}…")
            self._baseline_worker = BaselineWorker(data, self.fcols)
            self._baseline_worker.finished.connect(self._on_baseline_ready)
            self._baseline_worker.start()

    def _on_baseline_ready(self, preds: np.ndarray):
        self.base_preds = preds
        self.mod_preds  = preds.copy()
        self.panel_base.draw(self.df_paths, preds, preds, "Baseline",        gdf_underlay=self.gdf_base)
        self.panel_mod.draw( self.df_paths, preds, preds, "No modification", gdf_underlay=self.gdf_base)
        self._update_stats(preds)
        self._set_controls_enabled(True)
        self.lbl_status.setText("Ready — paint with the brush to modify the landscape")
        self.manager.precompute_all_async(
            skip_fort     = self.fort,
            on_fort_ready = self._on_background_fort_ready,
        )

    def _on_background_fort_ready(self, fort: str):
        if self.lbl_status.text().startswith("Ready"):
            self.lbl_status.setText(f"Ready — {fort} cached")

    def _on_fort_changed(self, fort: str):
        if fort != self.fort:
            self._load_fort(fort)

    # ==================================================================
    # Busy indicator  (colour only — no size change)
    # ==================================================================

    def _set_controls_enabled(self, enabled: bool):
        self.fort_combo.setEnabled(enabled)
        self.btn_apply.setEnabled(enabled)
        if enabled:
            self.status_frame.setStyleSheet(
                f"background:{PANEL_BG}; border:1px solid #555577; border-radius:6px;"
            )
            self.lbl_status.setStyleSheet(
                "color:#ccccff; font-size:10px; border:none; background:transparent;"
            )
        else:
            self.status_frame.setStyleSheet(
                "background:#5c1010; border:2px solid #c62828; border-radius:6px;"
            )
            self.lbl_status.setStyleSheet(
                "color:white; font-size:10px; font-weight:bold;"
                "border:none; background:transparent;"
            )

    # ==================================================================
    # Landcover rendering
    # ==================================================================

    def _get_dissolved(self):
        """
        Return the dissolved GeoDataFrame for the current gdf_cur.

        Result is cached in ``_dissolved_cache`` and only recomputed when
        ``gdf_cur`` has changed.  Callers must call ``_invalidate_dissolved()``
        whenever they modify ``gdf_cur``.
        """
        if self._dissolved_cache is None:
            self._dissolved_cache = self.gdf_cur.dissolve(
                by="landcover_class", as_index=False
            )
        return self._dissolved_cache

    def _invalidate_dissolved(self):
        """Mark the dissolve cache stale.  Call after any gdf_cur mutation."""
        self._dissolved_cache = None

    def _draw_landcover_full(self):
        """
        Full redraw: dissolve (cached), paint, decorate, snapshot for blit.

        Called only on: fort load, reset, and after Apply completes.
        NOT called during drag — that uses _blit_circle exclusively.
        """
        # Clear stale live patches from axes before redrawing
        self._live_patches = []

        ax = self.ax_lc
        ax.cla()
        ax.set_facecolor(PANEL_BG)

        dissolved = self._get_dissolved()
        for code, (_, color) in LC_LABELS.items():
            sub = dissolved[dissolved["landcover_class"] == code]
            if not sub.empty:
                sub.plot(ax=ax, color=color, edgecolor="none", linewidth=0, alpha=1.0)

        # Show committed edits as dashed circles
        for edit in self.edits:
            color  = LC_LABELS.get(edit["landcover_class"], ("?", "#999"))[1]
            cx, cy = edit["geometry"].centroid.x, edit["geometry"].centroid.y
            ax.add_patch(Circle(
                (cx, cy), edit["radius"],
                lw=1.2, edgecolor="white", linestyle="--",
                facecolor=color, alpha=0.45, zorder=5,
            ))

        ax.set_title(
            f"{self.fort} — Landcover  (paint circles to modify landscape)",
            color="white", fontsize=10, fontweight="bold",
        )
        ax.set_xlabel("Easting (m)",  color="white", fontsize=8)
        ax.set_ylabel("Northing (m)", color="white", fontsize=8)
        ax.tick_params(colors="white", labelsize=7)
        handles = [Patch(color=v[1], label=v[0]) for v in LC_LABELS.values()]
        ax.legend(handles=handles, fontsize=7, loc="lower left",
                  facecolor=DARK_BG, edgecolor="#555577", labelcolor="white")
        # Use fixed margins instead of tight_layout to avoid figure resize
        self.fig_lc.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.08)
        self.canvas_lc.draw()
        self._bg_cache = self.canvas_lc.copy_from_bbox(self.fig_lc.bbox)

    def _blit_circle(self, cx: float, cy: float):
        """
        Stamp one circle onto the canvas via blit — zero GDF work.

        Restores the cached background bitmap, redraws all live patches
        plus the new one, then blits the result.
        """
        if self._bg_cache is None:
            return
        color = LC_LABELS.get(self.selected_lc, ("?", "#999"))[1]
        patch = Circle(
            (cx, cy), self.brush_radius,
            lw=1.2, edgecolor="white", linestyle="--",
            facecolor=color, alpha=0.5, zorder=5,
        )
        self.ax_lc.add_patch(patch)
        self._live_patches.append(patch)

        self.canvas_lc.restore_region(self._bg_cache)
        for p in self._live_patches:
            self.ax_lc.draw_artist(p)
        self.canvas_lc.blit(self.fig_lc.bbox)

    # ==================================================================
    # Stats
    # ==================================================================

    def _update_stats(self, preds: np.ndarray):
        b = self.base_preds.mean()
        m = preds.mean()
        d = m - b
        self.lbl_base.setText(f"Baseline μ: {b:.4f}")
        self.lbl_mod.setText( f"Modified μ: {m:.4f}")
        self.lbl_d.setText(   f"Δ: {d:+.4f}  ({d / (abs(b) + 1e-9) * 100:+.1f}%)")

    # ==================================================================
    # Brush size
    # ==================================================================

    def _on_brush_size_changed(self, val: int):
        self.brush_radius = val

    # ==================================================================
    # Canvas resize — rebuild blit cache
    # ==================================================================

    def _on_canvas_resize(self, event):
        """
        Triggered when the FigureCanvas is resized (e.g. window resize,
        or sidebar interaction causing a Qt layout pass).

        The old ``_bg_cache`` bitmap is now the wrong size and must be
        rebuilt.  We do a full redraw so the cache matches the new
        canvas dimensions exactly.  Any in-progress drag is also cancelled
        to avoid applying patches built at the old scale.
        """
        self._press_xy     = None
        self._live_patches = []
        self._bg_cache     = None
        # Rebuild cache at the new size — but only if fort data is loaded
        if hasattr(self, "gdf_cur"):
            self._draw_landcover_full()

    # ==================================================================
    # Mouse interaction
    # ==================================================================

    def _on_press(self, event):
        if event.inaxes != self.ax_lc or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        # Record start position but don't blit yet — wait for motion or release
        # so a single tap doesn't immediately commit a circle
        self._press_xy     = (event.xdata, event.ydata)
        self._live_patches = []

    def _on_motion(self, event):
        if not self._press_xy or event.inaxes != self.ax_lc:
            return
        if event.xdata is None or event.ydata is None:
            return

        # First motion event: blit the initial circle at the press position
        if not self._live_patches:
            self._blit_circle(*self._press_xy)

        lx, ly = self._live_patches[-1].center
        if np.hypot(event.xdata - lx, event.ydata - ly) < self.brush_radius * 0.4:
            return
        self._blit_circle(event.xdata, event.ydata)

    def _on_release(self, event):
        if not self._press_xy or event.button != 1:
            return

        px, py         = self._press_xy
        self._press_xy = None

        # Single tap with no drag — commit exactly one circle at click position
        if not self._live_patches:
            self._blit_circle(px, py)

        if not self._live_patches:
            return

        geom = unary_union([
            Point(p.center).buffer(self.brush_radius, resolution=16)
            for p in self._live_patches
        ])
        self._live_patches = []

        if geom.is_empty or geom.area < 1:
            return

        new_edit = {
            "geometry":        geom,
            "landcover_class": self.selected_lc,
            "elev_offset":     self.elev_offset,
            "radius":          self.brush_radius,
        }
        self.edits.append(new_edit)
        self._invalidate_dissolved()
        self.gdf_cur = apply_overlay(self.gdf_cur, [new_edit], FORT_CRS[self.fort])

        lc_name = LC_LABELS.get(self.selected_lc, ("?",))[0]
        n = len(self.edits)
        self.lbl_boxes.setText(str(n))
        self.lbl_status.setText(
            f"Painted {lc_name} {self.elev_offset:+d}m "
            f"({n} edit{'s' if n != 1 else ''}) — press Apply when done"
        )
        self._draw_landcover_full()

    # ==================================================================
    # Apply / Reset
    # ==================================================================

    def _apply(self):
        if not self.edits:
            self.lbl_status.setText("Paint on the map before applying.")
            return
        if self.worker and self.worker.isRunning():
            return

        # gdf_cur is already up to date — just rebuild the spatial DB
        sdb_mod  = build_modified_db(self.gdf_cur, self.sdb_base)
        lc_names = ", ".join(dict.fromkeys(
            LC_LABELS.get(e["landcover_class"], ("?",))[0] for e in self.edits
        ))
        self.lbl_status.setText(f"Running inference — {len(self.edits)} edit(s): {lc_names}…")
        self._set_controls_enabled(False)

        boxes_for_worker = [
            (*e["geometry"].bounds, e["landcover_class"], e.get("elev_offset", 0))
            for e in self.edits
        ]
        self.worker = InferenceService(
            df_paths       = self.df_paths,
            sdb_base       = self.sdb_base,
            sdb_mod        = sdb_mod,
            baseline_preds = self.base_preds,
            boxes          = boxes_for_worker,
            models         = self.models,
            fcols          = self.fcols,
        )
        self.worker.progress.connect(self.lbl_status.setText)
        self.worker.finished.connect(self._on_inference_done)
        self.worker.start()

    def _on_inference_done(self, preds: np.ndarray):
        self.mod_preds = preds
        lc_names = ", ".join(dict.fromkeys(
            LC_LABELS.get(e["landcover_class"], ("?",))[0] for e in self.edits
        ))
        self.panel_mod.draw(self.df_paths, preds, self.base_preds,
                            lc_names, gdf_underlay=self.gdf_cur)
        self._update_stats(preds)
        self.lbl_status.setText("Done — paint more or clear all.")
        self._set_controls_enabled(True)

    def _reset(self):
        self.edits            = []
        self._live_patches    = []
        self._dissolved_cache = None
        self.gdf_cur          = self.gdf_base.copy()
        self.mod_preds        = self.base_preds.copy()
        self.lbl_boxes.setText("0")
        self._draw_landcover_full()
        self.panel_mod.draw(self.df_paths, self.base_preds, self.base_preds,
                            "No modification", gdf_underlay=self.gdf_base)
        self._update_stats(self.base_preds)
        self.lbl_status.setText("All edits cleared.")