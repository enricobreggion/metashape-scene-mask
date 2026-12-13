"""Single-owner model inference with bounded CPU preparation and GPU batches."""

from __future__ import annotations

import gc
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice
from typing import Any, Iterable, Iterator

from PIL import Image

from .categories import LABEL_MAP, class_ids_for_labels
from .config import MODEL_ID, MODEL_REVISION, Config
from .errors import is_memory_error
from .imaging import fit_size
from .predictions import MaskComposer, RawPrediction, view_stages

LOG = logging.getLogger(__name__)


@dataclass
class Prepared:
    inputs: dict[str, Any]
    side: int
    box: tuple[int, int, int, int]
    size: tuple[int, int]


def bounded_prepare(executor, function, items: Iterable, limit: int) -> Iterator:
    """Hold at most limit prepared items; never queue an entire photograph."""
    pending = deque()
    iterator = iter(items)
    try:
        for item in islice(iterator, limit):
            pending.append(executor.submit(function, item))
        while pending:
            value = pending.popleft().result()
            following = next(iterator, None)
            if following is not None:
                pending.append(executor.submit(function, following))
            yield value
    finally:
        for future in pending:
            future.cancel()


class Segmenter:
    """Own the model on one thread. CPU parallelism is internal to PyTorch."""

    def __init__(self, config: Config) -> None:
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.torch = torch
        self.inference_calls = 0
        self.config = config
        self.device = config.device
        if self.device == "auto":
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else (
                    "mps"
                    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                    else "cpu"
                )
            )
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this Python environment; choose Auto or CPU")
        if self.device == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise ValueError("Apple MPS is unavailable; choose Auto or CPU")
        self.batch_size = config.gpu_batch_size if self.device != "cpu" else 1
        for local in (True, False):
            try:
                options = {"revision": MODEL_REVISION, "local_files_only": local or config.offline}
                self.processor = AutoImageProcessor.from_pretrained(
                    MODEL_ID, use_fast=False, **options
                )
                self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
                    MODEL_ID, use_safetensors=True, **options
                )
                break
            except OSError:
                if not local or config.offline:
                    raise
        labels = {
            int(key): label.strip().lower() for key, label in self.model.config.id2label.items()
        }
        if labels != LABEL_MAP:
            raise ValueError("Checkpoint class mapping does not match the analysis archive format")
        self.class_ids = class_ids_for_labels(self.model.config.id2label, config.selected_labels)
        self.model.eval().to(self.device)
        LOG.info(
            "Model loaded: device=%s batch=%s revision=%s",
            self.device,
            self.batch_size,
            MODEL_REVISION,
        )
        LOG.info("Selected categories: %s; model class IDs: %s", config.categories, self.class_ids)

    def release_cache(self) -> None:
        gc.collect()
        try:
            if self.device == "cuda":
                self.torch.cuda.empty_cache()
            elif self.device == "mps":
                self.torch.mps.empty_cache()
        except RuntimeError:
            LOG.debug("Accelerator cache could not be released", exc_info=True)

    def prepare(self, image: Image.Image) -> Prepared:
        size = fit_size(image.size, 1280)
        small = image if size == image.size else image.resize(size, Image.Resampling.LANCZOS)
        side = max(small.size)
        x, y = (side - small.width) // 2, (side - small.height) // 2
        box = (x, y, x + small.width, y + small.height)
        square = small
        if small.width != small.height:
            square = Image.new("RGB", (side, side), (124, 116, 104))
            square.paste(small, (x, y))
        try:
            inputs = self.processor(images=square, return_tensors="pt")
            return Prepared(dict(inputs), side, box, image.size)
        finally:
            if square is not small:
                square.close()
            if small is not image:
                small.close()

    def predict(self, image: Image.Image) -> RawPrediction:
        return self.predict_many([self.prepare(image)])[0]

    def _forward(self, items: list[Prepared]) -> list[RawPrediction]:
        torch = self.torch
        with torch.inference_mode():
            inputs = {
                key: torch.cat([item.inputs[key] for item in items], dim=0).to(self.device)
                for key in items[0].inputs
            }
            self.inference_calls += 1
            output = self.model(**inputs)
            classes = output.class_queries_logits.softmax(dim=-1)[..., :-1].float().cpu().numpy()
            masks = output.masks_queries_logits.sigmoid().float().cpu().numpy()
            return [RawPrediction(classes[index], masks[index]) for index in range(len(items))]

    def predict_many(self, items: list[Prepared]) -> list[RawPrediction]:
        results = []
        start = 0
        while start < len(items):
            signature = {
                key: (tuple(value.shape), value.dtype) for key, value in items[start].inputs.items()
            }
            end = start + 1
            while end < min(len(items), start + self.batch_size):
                other = {
                    key: (tuple(value.shape), value.dtype)
                    for key, value in items[end].inputs.items()
                }
                if other != signature:
                    break
                end += 1
            try:
                result = self._forward(items[start:end])
            except (RuntimeError, MemoryError) as error:
                if self.device == "cpu" or end - start == 1 or not is_memory_error(error):
                    raise
                error.__traceback__ = None
                self.batch_size = max(1, (end - start) // 2)
                LOG.warning("GPU memory exhausted; reducing batch size to %s", self.batch_size)
                self.release_cache()
                continue
            results.extend(result)
            start = end
        return results


def analyze_views(image, model, config, progress):
    """Yield every view once, independently of selected classes or thresholds."""

    def prepare_view(view):
        if view.global_view:
            resized = image.resize(fit_size(image.size, 1280), Image.Resampling.LANCZOS)
            try:
                return view, model.prepare(resized)
            finally:
                resized.close()
        with image.crop(view.box) as crop:
            if view.rotation:
                with crop.transpose(Image.Transpose.ROTATE_90) as turned:
                    return view, model.prepare(turned)
            return view, model.prepare(crop)

    completed = 0
    for stage in view_stages(image.size, config):
        pool_context = (
            ThreadPoolExecutor(max_workers=config.preprocess_workers)
            if config.preprocess_workers
            else nullcontext(None)
        )
        with pool_context as pool:
            prepared = (
                bounded_prepare(pool, prepare_view, stage, max(2, 2 * config.preprocess_workers))
                if pool
                else map(prepare_view, stage)
            )
            iterator = iter(prepared)
            while group := list(islice(iterator, model.batch_size)):
                progress(f"Analyzing scene views {completed + 1}-{completed + len(group)}")
                results = model.predict_many([item for _, item in group])
                for (view, _), prediction in zip(group, results):
                    yield view, prediction
                completed += len(group)


def segment(image, model, config, progress):
    composer = MaskComposer(
        image.size, class_ids_for_labels(LABEL_MAP, config.selected_labels), config
    )
    for view, prediction in analyze_views(image, model, config, progress):
        composer.add(view, prediction)
    progress("Expanding mask boundaries")
    return composer.finish()
