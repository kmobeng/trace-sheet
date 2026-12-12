# Lets tests in research/tests/ import the research scripts directly (e.g. `from render import ...`).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
