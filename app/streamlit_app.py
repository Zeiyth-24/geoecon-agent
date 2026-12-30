"""Primary Streamlit entry point delegating directly to the unified local GeoEcon workspace."""
from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().with_name("geoecon_v2.py")), run_name="__main__")
