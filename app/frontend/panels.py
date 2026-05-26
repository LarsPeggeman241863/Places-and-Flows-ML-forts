"""
panels.py — Places & Flows
===========================
Reusable PyQt6 widget for rendering a hexagonal arousal prediction map.

Design rationale
----------------
``PredPanel`` is purely a *display* widget — it receives data and
renders it.  It owns its own Matplotlib figure and axes but has no
knowledge of forts, models, or inference logic.  Keeping it here
(separate from ``app_window.py``) means it can be reused, subclassed,
or replaced without touching the main window logic.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import RegularPolygon
from matplotlib.collections import PatchCollection

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QSizePolicy

from config import LC_LABELS, HEX_SIZE
from theme import DARK_BG, PANEL_BG


class PredPanel(QWidget):
    """
    A self-contained widget that renders a hexagonal arousal heatmap
    over a semi-transparent landcover underlay.

    The colour scale is locked to the *baseline* prediction range so
    that baseline and modified panels are directly comparable.

    Parameters
    ----------
    title : str
        Panel title displayed above the axes (e.g. ``"Baseline Arousal"``).
    parent : QWidget, optional
        Parent widget.
    """

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title

        # --- Matplotlib figure wired into a Qt canvas ---
        self.fig  = Figure(facecolor=DARK_BG)
        self.ax   = self.fig.add_axes([0.08, 0.10, 0.78, 0.82])
        self.cax  = self.fig.add_axes([0.89, 0.10, 0.03, 0.82])
        self.ax.set_facecolor(PANEL_BG)

        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_axis_style(self):
        """Apply consistent dark-theme styling to the axes."""
        self.ax.tick_params(colors="white", labelsize=7)
        self.ax.set_xlabel("Easting",  color="white", fontsize=8)
        self.ax.set_ylabel("Northing", color="white", fontsize=8)
        for sp in self.ax.spines.values():
            sp.set_edgecolor("#555577")

    # ------------------------------------------------------------------
    # Public api
    # ------------------------------------------------------------------

    def draw(
        self,
        df: pd.DataFrame,
        preds: np.ndarray,
        base_preds: np.ndarray,
        subtitle: str = "",
        gdf_underlay: gpd.GeoDataFrame = None,
    ):
        """
        Render a new prediction map onto this panel.

        Parameters
        ----------
        df : pd.DataFrame
            Path grid points with columns ``x``, ``y``.
        preds : np.ndarray
            Predicted phasic-Z scores to display (may be baseline or modified).
        base_preds : np.ndarray
            Baseline predictions — used only to anchor the colour scale
            and compute the Δ statistic in the title.
        subtitle : str, optional
            Short annotation appended to the panel title (e.g. ``"Forest +2m"``).
        gdf_underlay : gpd.GeoDataFrame, optional
            Landcover polygons drawn as a faint background layer.
            Pass the *modified* GDF when showing the modified panel so
            the overlay boxes are reflected in the underlay.
        """
        self.ax.cla()
        self.cax.cla()
        self.ax.set_facecolor(PANEL_BG)
        self._apply_axis_style()

        # Colour scale anchored to baseline range for comparability
        data_min = min(np.percentile(base_preds, 2), np.percentile(preds, 2))
        data_max = max(np.percentile(base_preds, 98), np.percentile(preds, 98))
        margin   = (data_max - data_min) * 0.05
        vmin, vmax = data_min - margin, data_max + margin

        # Faint landcover underlay
        if gdf_underlay is not None:
            for code, (_, color) in LC_LABELS.items():
                sub = gdf_underlay[gdf_underlay["landcover_class"] == code]
                if not sub.empty:
                    sub.plot(
                        ax=self.ax, color=color, edgecolor="#00000022",
                        linewidth=0.3, alpha=0.3, zorder=1,
                    )

        # Hexagonal prediction glyphs
        patches, colors = [], []
        for xx, yy, v in zip(df["x"], df["y"], preds):
            patches.append(
                RegularPolygon((xx, yy), 6, radius=HEX_SIZE, orientation=0)
            )
            colors.append(v)

        col = PatchCollection(
            patches, cmap="RdYlGn_r", alpha=0.85, edgecolors="none"
        )
        col.set_array(np.array(colors))
        col.set_clim(vmin, vmax)
        col.set_zorder(2)
        self.ax.add_collection(col)

        pad = 80
        self.ax.set_xlim(df["x"].min() - pad, df["x"].max() + pad)
        self.ax.set_ylim(df["y"].min() - pad, df["y"].max() + pad)
        self.ax.set_aspect("equal")

        # Title with delta statistics
        delta   = preds.mean() - base_preds.mean()
        delta_p = delta / (abs(base_preds.mean()) + 1e-9) * 100
        title_str = (
            f"{self.title}\n"
            f"μ={preds.mean():.4f}  Δ{delta:+.4f} ({delta_p:+.1f}%)"
            + (f"  [{subtitle}]" if subtitle else "")
        )
        self.ax.set_title(title_str, color="white", fontsize=9, fontweight="bold")

        # Colourbar
        cb = self.fig.colorbar(col, cax=self.cax)
        cb.set_label("Phasic Z", color="white", fontsize=8)
        cb.ax.yaxis.set_tick_params(color="white", labelsize=7)
        plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")

        self.canvas.draw_idle()