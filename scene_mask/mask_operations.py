"""Mask operations are expressed in excluded pixels, not PNG brightness."""

from __future__ import annotations

OPERATIONS = (
    ("union", "Add to mask (union)"),
    ("replace", "Replace from selected classes"),
    ("subtract", "Unmask selected classes (subtract)"),
    ("intersect", "Keep only the intersection"),
    ("xor", "Toggle selected areas (XOR)"),
    ("clear", "Remove masks"),
    ("invert", "Invert current masks"),
)
DIRECT_OPERATIONS = {"clear", "invert"}
NATIVE_OPERATIONS = {
    "union": "MaskOperationUnion",
    "replace": "MaskOperationReplacement",
    "subtract": "MaskOperationDifference",
    "intersect": "MaskOperationIntersection",
}


def xor_grayscale(existing, stream, length: int, block_size: int = 1024 * 1024) -> bytes:
    """0 means excluded in Metashape images. Operate in bounded native C chunks."""
    if existing is not None and len(existing) != length:
        raise ValueError("Existing mask size does not match the photo")
    result = bytearray(length)
    previous = memoryview(existing) if existing is not None else None
    for offset in range(0, length, block_size):
        size = min(block_size, length - offset)
        current = stream.read(size)
        if len(current) != size:
            raise ValueError("Candidate mask data is truncated")
        white = (1 << (size * 8)) - 1
        a = (
            int.from_bytes(previous[offset : offset + size], "little")
            if previous is not None
            else white
        )
        b = int.from_bytes(current, "little")
        result[offset : offset + size] = (white ^ (a ^ b)).to_bytes(size, "little")
    if stream.read(1):
        raise ValueError("Candidate mask data has unexpected trailing bytes")
    return bytes(result)
