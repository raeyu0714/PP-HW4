"""Helpers for profiler report filenames across Nsight Compute versions."""
from pathlib import Path


def find_ncu_report(base):
    """Return the exported NCU report for a base path, if present."""
    base = Path(base)
    for suffix in (".ncu-rep", ".ncu-repz"):
        candidate = Path(str(base) + suffix)
        if candidate.is_file():
            return candidate
    return None