
"""
Application launcher.

Starts Prometheus metrics before starting Streamlit.
"""

from pathlib import Path

from streamlit.web import bootstrap

from src.monitoring.runtime import get_monitor


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

APP_DIRECTORY = Path(__file__).resolve().parent

APP_FILE = APP_DIRECTORY / "app.py"


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    # Start the shared Prometheus monitor before Streamlit.
    get_monitor()

    bootstrap.run(
        main_script_path=str(APP_FILE),
        is_hello=False,
        args=[],
        flag_options={}
    )
