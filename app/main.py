"""Dashboard entry point. Run with: streamlit run app/main.py"""

import sys
from pathlib import Path

# Streamlit puts this folder on the path rather than the project root.
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.dashboard import render  # noqa: E402

render()
