#!/usr/bin/env python3
"""Compatibility entry point for the shared video job client."""
from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    entry = Path(__file__).resolve().parents[3] / "scripts/video_job.py"
    run_path(str(entry), run_name="__main__")
