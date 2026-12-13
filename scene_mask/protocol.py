"""Small atomic messages between the GUI and an isolated worker process."""

from __future__ import annotations

import json
import os
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 3


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    # Windows readers may briefly hold the destination without delete sharing.
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.01 * (attempt + 1))


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return payload


def contained_file(path: Path, directory: Path) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_file() or directory.resolve() not in resolved.parents:
        raise ValueError("Worker output must be a regular file inside its job directory")
    return resolved


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(33)
    if (
        len(header) != 33
        or header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[12:16] != b"IHDR"
        or header[24:26] != bytes((8, 0))
    ):
        raise ValueError("Expected an 8-bit grayscale PNG mask")
    return struct.unpack(">II", header[16:24])


@dataclass(frozen=True)
class Photo:
    camera_key: int
    label: str
    source: str
    size: tuple[int, int]

    def __post_init__(self) -> None:
        if type(self.camera_key) is not int or self.camera_key < 0:
            raise ValueError("Invalid camera key")
        if len(self.size) != 2 or any(type(value) is not int or value < 1 for value in self.size):
            raise ValueError("Photo dimensions must be positive integers")
        if not isinstance(self.source, str) or not Path(self.source).is_absolute():
            raise ValueError("Photo source must be an absolute path")
        if not isinstance(self.label, str):
            raise ValueError("Photo label must be a string")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["size"] = list(self.size)
        return result

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Photo:
        return cls(values["camera_key"], values["label"], values["source"], tuple(values["size"]))


def validate_receipt(
    payload: dict[str, Any], attempt_id: str, photo: Photo, directory: Path
) -> Path | None:
    if payload.get("protocol") != PROTOCOL_VERSION or payload.get("attempt_id") != attempt_id:
        raise ValueError("Worker receipt belongs to a different job or protocol")
    if payload.get("photo") != photo.to_dict() or type(payload.get("ok")) is not bool:
        raise ValueError("Worker receipt does not match the requested photo")
    if not payload["ok"]:
        return None
    path = contained_file(Path(payload["mask"]), directory)
    if png_size(path) != photo.size:
        raise ValueError("Mask dimensions do not match the original raster")
    return path
