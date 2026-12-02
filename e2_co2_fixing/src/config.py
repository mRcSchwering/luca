import os
from pathlib import Path

RUNSDIR = Path(__file__).parent.parent / "runs"
DEBUG = bool(os.getenv("DEBUG", ""))
DEVICE = os.getenv("DEVICE", "cpu")
