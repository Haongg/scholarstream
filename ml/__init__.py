"""VIGIL-based risk-controlled multi-label continual learning for ScholarStream."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTAINER_ML_PYTHON = Path("/opt/ml/bin/python")
DEFAULT_LOCAL_ML_PYTHON = PROJECT_ROOT / ".venv-ml" / "bin" / "python"


def resolve_ml_python() -> Path | None:
    """Locate the isolated ML Python interpreter (/opt/ml or .venv-ml) if available."""
    configured = os.getenv("ML_PYTHON_BIN")
    if configured:
        candidate = Path(configured)
        if candidate.exists():
            return candidate
    for candidate in (DEFAULT_CONTAINER_ML_PYTHON, DEFAULT_LOCAL_ML_PYTHON):
        if candidate.exists():
            return candidate
    return None
