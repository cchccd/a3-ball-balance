"""Experiments on balance, perception and recovery in MuJoCo."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
MODEL = ROOT / "assets" / "free.xml"
