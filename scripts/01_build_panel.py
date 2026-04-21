"""Stage 1: build the DJ30 return panel.

    python scripts/01_build_panel.py [--synthetic]

If the network is unavailable, pass --synthetic to use the reproducible
synthetic DJ30-like panel defined in src/panel.py.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.panel import main

if __name__ == "__main__":
    main()
