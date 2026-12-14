"""Vercel ASGI entrypoint for the Streamlit dashboard.

Vercel loads this module as a Python ASGI application. Keep the UI itself in
streamlit_app.py so local Streamlit launches and Community Cloud deployments
continue to use their existing entrypoint.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)

# Ensure project packages resolve consistently in production and local checks.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

app = st.App(PROJECT_ROOT / "streamlit_app.py")
