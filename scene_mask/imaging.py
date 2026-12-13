"""Raster orientation, tile geometry, and mask finishing; no neural dependencies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .config import Config

TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def fit_size(size: tuple[int, int], maximum: int) -> tuple[int, int]:
    scale = min(1.0, maximum / max(size))
    return tuple(max(1, round(value * scale)) for value in size)


def tile_starts(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    step = max(1, round(tile * (1 - overlap)))
    positions = list(range(0, length - tile + 1, step))
    if positions[-1] != length - tile:
        positions.append(length - tile)
    return positions


def undo_orientation(image: Image.Image, orientation: int) -> Image.Image:
    inverse = {6: 8, 8: 6}.get(orientation, orientation)
    return image.transpose(TRANSPOSE[inverse]) if inverse in TRANSPOSE else image


def load_photo(
    path: Path, expected_size: tuple[int, int], config: Config
) -> tuple[Image.Image, int]:
    if expected_size[0] * expected_size[1] > config.max_image_pixels:
        raise ValueError("Photo exceeds max_image_pixels; decode was not attempted")
    with Image.open(path) as source:
        if source.format not in {"JPEG", "MPO", "PNG", "TIFF"}:
            raise ValueError("Supported formats: 8-bit JPEG/MPO, PNG, and single-page TIFF")
        source.seek(0)
        if source.format == "TIFF" and getattr(source, "n_frames", 1) != 1:
            raise ValueError("Multi-page TIFF images are not supported")
        if source.mode not in {"RGB", "RGBA", "L", "P"}:
            raise ValueError(f"Unsupported image mode {source.mode}; use an 8-bit image")
        if source.size != expected_size:
            raise ValueError(
                f"Source dimensions {source.size} differ from Metashape {expected_size}"
            )
        orientation = int(source.getexif().get(274, 1))
        image = source.convert("RGB")
    if orientation in TRANSPOSE:
        upright = image.transpose(TRANSPOSE[orientation])
        image.close()
        image = upright
    return image, orientation


def expansion_radius(size: tuple[int, int], config: Config) -> int:
    amount = config.expand_pixels
    if config.scale_expansion:
        amount = round(amount * max(size) / config.reference_edge)
        if config.expand_pixels:
            amount = max(2, amount)
    return amount


def finish_mask(mask: np.ndarray, config: Config) -> tuple[np.ndarray, int]:
    radius = expansion_radius((mask.shape[1], mask.shape[0]), config)
    if radius:
        temporary = np.empty_like(mask)
        ndimage.binary_closing(
            mask, structure=np.ones((3, 3), bool), output=temporary, border_value=0
        )
        np.logical_or(mask, temporary, out=mask)
        ndimage.maximum_filter(mask, size=2 * radius + 1, output=temporary)
        mask = temporary
    return mask, radius


def save_mask(
    mask: np.ndarray,
    orientation: int,
    size: tuple[int, int],
    path: Path,
    raw_path: Path | None = None,
) -> None:
    pixels = np.empty(mask.shape, dtype=np.uint8)
    pixels[:] = 255
    pixels[mask] = 0
    raster = Image.fromarray(pixels)
    restored = undo_orientation(raster, orientation)
    try:
        if restored.size != size:
            raise ValueError("Oriented mask dimensions differ from the source raster")
        temporary = path.with_suffix(".part")
        restored.save(temporary, format="PNG", compress_level=1)
        temporary.replace(path)
        if raw_path is not None:
            raw_path.write_bytes(restored.tobytes())
    finally:
        if restored is not raster:
            restored.close()
        raster.close()
