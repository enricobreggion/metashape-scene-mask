"""Small host/Qt adapters; never retry a mutating API call after a TypeError."""

from __future__ import annotations

import re
import sys


def version_tuple(text: str) -> tuple[int, int, int]:
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", str(text))
    if not match:
        raise ValueError(f"Unrecognized Metashape version: {text}")
    return tuple(int(part or 0) for part in match.groups())


def check_host(api) -> None:
    if sys.version_info < (3, 8):
        raise RuntimeError("The Metashape UI requires embedded Python 3.8 or newer")
    if version_tuple(api.app.version) < (1, 8, 0):
        raise RuntimeError("Metashape Professional 1.8 or newer is required")
    for name in ("addMenuItem", "removeMenuItem"):
        if not callable(getattr(api.app, name, None)):
            raise RuntimeError(
                "This Metashape build does not provide the required GUI scripting API"
            )


def enum_value(container, group: str, member: str):
    scoped = getattr(container, group, None)
    if scoped is not None and hasattr(scoped, member):
        return getattr(scoped, member)
    if hasattr(container, member):
        return getattr(container, member)
    raise RuntimeError(f"Required API enum is unavailable: {group}.{member}")


def dialog_exec(dialog):
    method = getattr(dialog, "exec", None) or getattr(dialog, "exec_", None)
    if not callable(method):
        raise RuntimeError("The Qt dialog execution API is unavailable")
    return method()


def frame_token(chunk) -> tuple[str, int]:
    frame = chunk.frame
    key = getattr(frame, "key", None)
    if key is not None:
        return "key", key
    if type(frame) is int:
        return "index", frame
    raise RuntimeError("The active Metashape frame could not be identified")


def supports_mask_frames(api) -> bool:
    task_class = getattr(getattr(api, "Tasks", None), "GenerateMasks", None)
    if callable(task_class):
        return hasattr(task_class(), "frames")
    version = getattr(api.app, "version", None)
    return version is not None and version_tuple(version) >= (2, 2, 0)
