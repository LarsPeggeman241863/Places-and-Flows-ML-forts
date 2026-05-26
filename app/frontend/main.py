"""
main.py — Places & Flows
=========================
Application entry point.  Boots the app in three lines.

Import path note
----------------
Run from the project ``app/`` directory so that ``api``,
``inference``, and ``feature_engineering`` are all on sys.path:

    cd app
    python frontend/main.py
"""

import sys
from pathlib import Path

# Ensure app/ is on sys.path so all packages resolve correctly
_APP_DIR = Path(__file__).resolve().parent.parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from PyQt6.QtWidgets import QApplication
from api import FortService
from frontend.app_window import App


def main():
    """Load all data and launch the PyQt6 application."""
    service = FortService()
    app     = QApplication.instance() or QApplication(sys.argv)
    win     = App(service)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()