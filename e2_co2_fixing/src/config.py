import os
from pathlib import Path

DEBUG = bool(os.getenv("DEBUG", ""))
DEVICE = os.getenv("DEVICE", "cpu")

RUNSDIR = Path(__file__).parent.parent / "runs"
IMGSDIR = Path(__file__).parent.parent / "docs" / "imgs"
