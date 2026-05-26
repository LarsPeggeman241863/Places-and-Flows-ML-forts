"""
theme.py — Places & Flows
=========================
Dark-theme colour palette and Qt stylesheet helpers.

All visual identity lives here. Changing a colour or widget style
means editing this file only — no hunting across UI modules.
"""

from PyQt6.QtWidgets import QGroupBox  # noqa: F401  (imported for type hints downstream)

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

DARK_BG  = "#1e1e2e"
"""Primary window / figure background."""

PANEL_BG = "#2a2a3e"
"""Secondary surface: sidebars, stat frames, axes backgrounds."""

ACCENT_GREEN = "#2e7d32"
"""Apply / confirm action colour."""

ACCENT_RED   = "#c62828"
"""Destructive / reset action colour."""

TEXT_PRIMARY   = "white"
TEXT_SECONDARY = "#ccccff"
TEXT_MUTED     = "#8888aa"
BORDER_COLOR   = "#555577"

# ---------------------------------------------------------------------------
# Reusable Qt stylesheet strings
# ---------------------------------------------------------------------------

def group_box_style() -> str:
    """
    Return a QSS string for QGroupBox widgets.

    Usage::

        my_group.setStyleSheet(group_box_style())
    """
    return (
        f"QGroupBox{{"
        f"color:{TEXT_PRIMARY};"
        f"border:1px solid {BORDER_COLOR};"
        f"border-radius:4px;"
        f"margin-top:6px;"
        f"}}"
        f"QGroupBox::title{{subcontrol-origin:margin;left:8px;}}"
    )


def combo_style() -> str:
    """Return a QSS string for QComboBox widgets."""
    return (
        f"background:{PANEL_BG};"
        f"color:{TEXT_PRIMARY};"
        f"border:1px solid {BORDER_COLOR};"
        f"padding:3px;"
    )


def spinbox_style() -> str:
    """Return a QSS string for QSpinBox widgets."""
    return (
        f"background:{PANEL_BG};"
        f"color:{TEXT_PRIMARY};"
        f"border:1px solid {BORDER_COLOR};"
        f"padding:3px;"
    )


def action_button_style(bg_color: str) -> str:
    """
    Return a QSS string for a coloured action button.

    Parameters
    ----------
    bg_color : str
        Hex colour for the button background (e.g. ACCENT_GREEN).
    """
    return (
        f"background:{bg_color};"
        f"color:{TEXT_PRIMARY};"
        f"border-radius:5px;"
        f"font-weight:bold;"
        f"font-size:11px;"
    )


def stat_frame_style() -> str:
    """Return a QSS string for the stats info frame."""
    return (
        f"background:{PANEL_BG};"
        f"border:1px solid {BORDER_COLOR};"
        f"border-radius:4px;"
    )


def label_style(size: int = 10) -> str:
    """Return a QSS string for secondary info labels."""
    return f"color:{TEXT_SECONDARY};font-size:{size}px;"


def muted_label_style(size: int = 9) -> str:
    """Return a QSS string for muted / hint labels."""
    return f"color:{TEXT_MUTED};font-size:{size}px;"