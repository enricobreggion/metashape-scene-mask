"""Validated, hardware-independent processing settings."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from .categories import CATEGORY_BY_KEY, DEFAULT_CATEGORIES

MODEL_ID = "facebook/mask2former-swin-large-ade-semantic"
MODEL_REVISION = "aa25c92404a40599614215e76514c79b427c7527"


@dataclass(frozen=True)
class Config:
    classes: tuple[str, ...] = ()
    categories: tuple[str, ...] = DEFAULT_CATEGORIES
    operation: str = "union"
    cache_format: str = "all"
    cache_mode: str = "reuse"
    save_analysis: bool = True
    cache_limit_gb: float = 0.0
    device: str = "auto"
    tile_sizes: tuple[int, ...] = (768, 1536)
    overlap: float = 0.25
    rotate_fine_tiles: bool = True
    mask_threshold: float = 0.48
    global_threshold: float = 0.60
    expand_pixels: int = 8
    scale_expansion: bool = True
    reference_edge: int = 6000
    mask_grass: bool = True
    mask_flowers: bool = True
    gpu_batch_size: int = 2
    cpu_threads: int = 0
    preprocess_workers: int = 1
    worker_photo_limit: int = 4
    worker_timeout_seconds: int = 1800
    retry_failed_photos: bool = True
    max_image_pixels: int = 200_000_000
    offline: bool = False

    def __post_init__(self) -> None:
        from .categories import ALL_LABELS

        if self.operation not in {
            "replace",
            "union",
            "subtract",
            "intersect",
            "xor",
            "clear",
            "invert",
        }:
            raise ValueError("Unknown mask operation")
        if self.cache_format not in {"compact", "full", "all"}:
            raise ValueError("Invalid cache format")
        if self.cache_mode not in {"reuse", "only", "refresh", "off"}:
            raise ValueError("Unknown analysis cache mode")
        if (
            type(self.cache_limit_gb) not in (int, float)
            or not math.isfinite(self.cache_limit_gb)
            or not 0 <= self.cache_limit_gb <= 10240
        ):
            raise ValueError(
                "cache_limit_gb must be 0 (automatic) or a positive limit up to 10240 GiB"
            )
        if not isinstance(self.classes, tuple) or any(
            type(label) is not str or label not in ALL_LABELS for label in self.classes
        ):
            raise ValueError("classes contains an unknown checkpoint label")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("classes must not contain duplicates")
        if not isinstance(self.categories, tuple):
            raise ValueError("categories must be an array")
        if not self.categories and not self.classes and self.operation not in {"clear", "invert"}:
            raise ValueError("Select at least one category to mask")
        if any(type(key) is not str or key not in CATEGORY_BY_KEY for key in self.categories):
            raise ValueError("categories contains an unknown category")
        if len(set(self.categories)) != len(self.categories):
            raise ValueError("categories must not contain duplicates")
        if self.device not in {"auto", "cpu", "mps", "cuda"}:
            raise ValueError("device must be auto, cpu, mps, or cuda")
        if not isinstance(self.tile_sizes, tuple) or not self.tile_sizes:
            raise ValueError("tile_sizes must be a non-empty array")
        if any(type(size) is not int or not 384 <= size <= 3072 for size in self.tile_sizes):
            raise ValueError("tile_sizes must contain integers between 384 and 3072")
        for name, maximum in (
            ("overlap", 0.75),
            ("mask_threshold", 1),
            ("global_threshold", 1),
        ):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= maximum
            ):
                raise ValueError(f"{name} must be a finite number between 0 and {maximum}")
        for name, minimum, maximum in (
            ("expand_pixels", 0, 100),
            ("reference_edge", 512, 100_000),
            ("gpu_batch_size", 1, 4),
            ("cpu_threads", 0, 256),
            ("preprocess_workers", 0, 2),
            ("worker_photo_limit", 1, 16),
            ("worker_timeout_seconds", 60, 86_400),
            ("max_image_pixels", 1, 1_000_000_000),
        ):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
        for name in (
            "rotate_fine_tiles",
            "scale_expansion",
            "mask_grass",
            "mask_flowers",
            "retry_failed_photos",
            "offline",
            "save_analysis",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["tile_sizes"] = list(self.tile_sizes)
        result["categories"] = list(self.categories)
        result["classes"] = list(self.classes)
        return result

    @property
    def vegetation_threshold(self) -> float:
        """Earlier configuration alias; new configurations use mask_threshold."""
        return self.mask_threshold

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Config:
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object")
        values = dict(values)
        if "vegetation_threshold" in values:
            legacy = values.pop("vegetation_threshold")
            if "mask_threshold" in values and values["mask_threshold"] != legacy:
                raise ValueError("mask_threshold conflicts with the legacy vegetation_threshold")
            values["mask_threshold"] = legacy
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError("Unsupported configuration options: " + ", ".join(sorted(unknown)))
        converted = dict(values)
        if isinstance(converted.get("tile_sizes"), list):
            converted["tile_sizes"] = tuple(converted["tile_sizes"])
        if isinstance(converted.get("categories"), list):
            converted["categories"] = tuple(converted["categories"])
        if isinstance(converted.get("classes"), list):
            converted["classes"] = tuple(converted["classes"])
        return cls(**converted)

    @property
    def selected_labels(self) -> tuple[str, ...]:
        from .categories import selected_labels

        return tuple(
            sorted(
                self.classes or selected_labels(self.categories, self.mask_grass, self.mask_flowers)
            )
        )

    @classmethod
    def load(cls, path: Path) -> Config:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
