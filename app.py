"""
app.py  --  Streamlit app entry point for deployment.

This is the main file Streamlit Cloud will run.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation.dashboard_clean import main

if __name__ == "__main__":
    main()
