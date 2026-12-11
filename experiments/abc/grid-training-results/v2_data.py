"""Compatibility entry point for src.reasonspace.paired.v2_data."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.reasonspace.paired.v2_data import SpatialTargets, make_splits, slot_errors

__all__ = ["SpatialTargets", "make_splits", "slot_errors"]
