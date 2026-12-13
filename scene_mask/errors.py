"""Classify recoverable hardware failures without hiding programming errors."""

from __future__ import annotations


def is_memory_error(error: BaseException) -> bool:
    message = str(error).lower()
    return (
        isinstance(error, MemoryError)
        or "out of memory" in message
        or "cannot allocate memory" in message
    )


def is_resource_error(error: BaseException) -> bool:
    if is_memory_error(error):
        return True
    return isinstance(error, (RuntimeError, NotImplementedError)) and any(
        token in str(error).lower()
        for token in ("cuda", "mps", "metal", "device-side assert", "device lost", "invalid buffer")
    )
