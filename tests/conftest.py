"""Make the plugin importable as a package, the way AstrBot loads it."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
