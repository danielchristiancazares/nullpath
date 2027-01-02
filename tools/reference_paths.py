"""Test data directories shared by the reference generators."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER_FIXTURES = ROOT / "tests" / "fixtures"
TRAJECTORY_DATA = ROOT / "trajectories" / "validation" / "test_data"
