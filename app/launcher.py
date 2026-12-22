
"""
Application launcher.

Starts Prometheus metrics before starting Streamlit.
"""

from pathlib import Path

from streamlit.web import bootstrap

from src.monitoring.runtime import start_metrics_server


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

APP_DIRECTORY = Path(__file__).resolve().parent

APP_FILE = APP_DIRECTORY / "app.py"


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    # 1. Start Prometheus independently of browser sessions.
    start_metrics_server()

    # 2. Start Streamlit in the same Python process.
    bootstrap.run(
        main_script_path=str(APP_FILE),
        is_hello=False,
        args=[],
        flag_options={}
    )
