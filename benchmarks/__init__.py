"""Reproducible CPU and CUDA comparisons for LiteTorch."""
from pathlib import Path
import subprocess


def source_version():
    root = Path(__file__).resolve().parents[1]
    # An extracted benchmark can be inside an unrelated workspace checkout.
    if not (root / ".git").exists():
        revision = "$Format:%H$"
        return (None if revision.startswith("$") else revision), None
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return revision, dirty
