"""Starts INFINITO Desktop from a checkout with pythonw (no console window), and is the built executable's entry."""
import os
import sys

desktop = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, desktop)
if not getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.join(os.path.dirname(desktop), "src"))

from infinito_desktop.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
