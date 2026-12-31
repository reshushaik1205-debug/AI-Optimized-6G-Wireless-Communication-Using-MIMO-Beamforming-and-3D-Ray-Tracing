"""Main Streamlit entry point for the AI-Optimized 6G Wireless Communication simulator."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure repository root is importable when running `streamlit run frontend/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.dashboard.pages.core_6g_dashboard import render_core_6g_page  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="AI-Optimized 6G Wireless Simulation",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_core_6g_page()


if __name__ == "__main__":
    main()
