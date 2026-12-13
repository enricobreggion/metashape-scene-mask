"""Per-user runtime locations; source distributions contain no user data."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "metashape-scene-mask"


def data_directory() -> Path:
    override = os.environ.get("SCENE_MASK_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share")))
    return base / APP_NAME


def cache_directory() -> Path:
    override = os.environ.get("SCENE_MASK_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return data_directory() / "model-cache"


def environment_python(root: Path) -> Path:
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def analysis_cache_directory() -> Path:
    override = os.environ.get("SCENE_MASK_ANALYSIS_CACHE_DIR")
    return (
        Path(override).expanduser().absolute() if override else data_directory() / "analysis-cache"
    )
