"""Lossless query predictions and category-independent view geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .config import Config
from .imaging import finish_mask, fit_size, tile_starts
from .parallel import ordered_map, view_workers


@dataclass(frozen=True)
class View:
    box: tuple[int, int, int, int]
    rotation: int = 0
    global_view: bool = False


def view_stages(size: tuple[int, int], config: Config):
    width, height = size
    yield [View((0, 0, width, height), global_view=True)]
    sizes = sorted(set(config.tile_sizes), reverse=True)
    for tile in sizes:
        views = []
        for y in tile_starts(height, tile, config.overlap):
            for x in tile_starts(width, tile, config.overlap):
                box = (x, y, min(width, x + tile), min(height, y + tile))
                views.append(View(box))
                if config.rotate_fine_tiles and tile == min(sizes):
                    views.append(View(box, rotation=90))
        yield views


def view_layout(view: View):
    x0, y0, x1, y1 = view.box
    size = (x1 - x0, y1 - y0)
    if view.global_view:
        size = fit_size(size, 1280)
    if view.rotation:
        size = size[::-1]
    small = fit_size(size, 1280)
    side = max(small)
    x, y = (side - small[0]) // 2, (side - small[1]) // 2
    return side, (x, y, x + small[0], y + small[1]), size


@dataclass
class RawPrediction:
    classes: np.ndarray
    masks: np.ndarray

    def __post_init__(self):
        # Identical layout/dtype on live and replay paths prevents layout-driven
        # reduction differences. No quantization or top-class approximation.
        self.classes = np.ascontiguousarray(self.classes, dtype=np.float32)
        self.masks = np.ascontiguousarray(self.masks, dtype=np.float32)
        if (
            self.classes.ndim != 2
            or self.masks.ndim != 3
            or self.classes.shape[0] != self.masks.shape[0]
            or self.classes.shape[1] != 150
        ):
            raise ValueError("Invalid query prediction shapes")
        for array in (self.classes, self.masks):
            if not np.isfinite(array).all() or (array < 0).any() or (array > 1).any():
                raise ValueError(
                    "Prediction probabilities must be finite values between zero and one"
                )
            array.flags.writeable = False

    def denominator(self):
        total = self.classes.sum(axis=-1, dtype=np.float32)
        denominator = np.einsum("q,qhw->hw", total, self.masks, optimize=False)
        return np.maximum(denominator, np.float32(1e-8), out=denominator)

    def score(self, class_ids: list[int], view: View, denominator=None, threshold=None):
        positive = self.classes[:, class_ids].sum(axis=-1, dtype=np.float32)
        numerator = np.einsum("q,qhw->hw", positive, self.masks, optimize=False)
        if denominator is None:
            denominator = self.denominator()
        np.divide(numerator, denominator, out=numerator)
        # Bilinear interpolation cannot create a higher peak. Keep a rounding margin.
        if threshold is not None and numerator.max() < threshold - 1e-5:
            return None
        side, box, size = view_layout(view)
        with Image.fromarray(numerator) as raster:
            with raster.resize((side, side), Image.Resampling.BILINEAR) as square:
                with square.crop(box) as crop:
                    with crop.resize(size, Image.Resampling.BILINEAR) as restored:
                        score = np.array(restored)
        return np.rot90(score, -1) if view.rotation else score


class MaskComposer:
    def __init__(self, size: tuple[int, int], class_ids: list[int], config: Config):
        self.size, self.class_ids, self.config = size, class_ids, config
        self.mask = np.zeros((size[1], size[0]), bool)

    def add(self, view: View, prediction: RawPrediction):
        self.merge(view, prediction.score(self.class_ids, view))

    def replay(self, views, read, progress):
        def compute(item):
            position, view = item
            return view, read(position).score(self.class_ids, view)

        results = ordered_map(compute, enumerate(views), view_workers(self.config))
        for index, (view, score) in enumerate(results, 1):
            progress(f"Cache match · no AI · view {index}/{len(views)}")
            self.merge(view, score)

    def merge(self, view, score):
        if view.global_view:
            with Image.fromarray(
                (score >= self.config.global_threshold).astype(np.uint8)
            ) as initial:
                with initial.resize(self.size, Image.Resampling.NEAREST) as native:
                    self.mask[:] = np.asarray(native, dtype=bool)
        else:
            x0, y0, x1, y1 = view.box
            self.mask[y0:y1, x0:x1] |= score >= self.config.mask_threshold

    def finish(self):
        return finish_mask(self.mask, self.config)
