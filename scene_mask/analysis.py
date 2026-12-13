"""Reuse a complete analysis before considering any neural model initialization."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from .analysis_cache import (
    AnalysisReader,
    AnalysisWriter,
    CorruptAnalysisError,
    MissingAnalysisError,
    encode_prediction,
)
from .cache_index import (
    CacheBusyError,
    CacheIndex,
    all_key,
    analysis_settings,
    cache_key,
    candidate_keys,
    compact_key,
    source_fingerprint,
)
from .categories import LABEL_MAP, class_ids_for_labels
from .compact import CompactMasks, read_mask
from .imaging import load_photo
from .parallel import ordered_map, view_workers
from .predictions import MaskComposer, view_stages

LOG = logging.getLogger(__name__)


def source_stat(path: Path) -> list[int]:
    value = path.stat()
    return [value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def process_analysis(photo, config, index: CacheIndex, get_model, progress):
    path = Path(photo.source)
    before = source_stat(path)
    if photo.size[0] * photo.size[1] > config.max_image_pixels:
        raise ValueError("Photo exceeds max_image_pixels")
    with Image.open(path) as header:
        header.seek(0)
        if header.size != photo.size:
            raise ValueError("Source raster dimensions differ from Metashape metadata")
        orientation = int(header.getexif().get(274, 1))
        orientation = orientation if orientation in range(1, 9) else 1
    class_ids = class_ids_for_labels(LABEL_MAP, config.selected_labels)
    fingerprint = None
    key = None
    if config.cache_mode != "off":
        progress("Checking reusable analysis")
        fingerprint = source_fingerprint(path, photo.size)
        key = cache_key(fingerprint, config)
    if key and config.cache_mode in {"reuse", "only"}:
        for lookup in candidate_keys(key, config):
            try:
                with AnalysisReader(
                    index,
                    lookup,
                    {
                        "source": fingerprint,
                        "analysis": analysis_settings(config),
                        "orientation": orientation,
                    },
                ) as reader:
                    orientation = reader.manifest["orientation"]
                    if type(orientation) is not int or orientation not in range(1, 9):
                        raise CorruptAnalysisError("Invalid cached orientation")
                    size = photo.size[::-1] if orientation in (5, 6, 7, 8) else photo.size
                    if lookup == all_key(key, config):
                        progress("All 150 · combining cached masks · no AI")
                        mask, radius = read_mask(reader, config, size, all_classes=True)
                    elif lookup == compact_key(key, config):
                        progress("Compact cache · exact mask · no AI")
                        mask, radius = read_mask(reader, config, size)
                    else:
                        views = [view for stage in view_stages(size, config) for view in stage]
                        if reader.manifest["view_count"] != len(views) or len(
                            reader.manifest["views"]
                        ) != len(views):
                            raise CorruptAnalysisError("Cached view plan does not match the photo")
                        composer = MaskComposer(size, class_ids, config)
                        composer.replay(views, reader.read, progress)
                        mask, radius = composer.finish()
                    if source_stat(path) != before:
                        raise ValueError("Source photo changed during mask composition")
                    return (
                        mask,
                        orientation,
                        radius,
                        {
                            "cache_hit": True,
                            "cache_saved": False,
                            "cache_bytes": reader.manifest["bytes"],
                            "model_calls": 0,
                            "device": "cache",
                            "batch_size": 0,
                            "source_stat": before,
                        },
                    )
            except (
                MissingAnalysisError,
                CorruptAnalysisError,
                OSError,
                CacheBusyError,
                KeyError,
            ) as error:
                LOG.info("Cache unavailable: %s", error)
        if config.cache_mode == "only":
            raise MissingAnalysisError(
                "No matching selection and thresholds or full analysis. AI was not started."
            )
    if key and config.cache_format == "all":
        key = all_key(key, config)
    elif key and config.cache_format == "compact":
        key = compact_key(key, config)
    # Importing this module does not import torch. The provider below is the only
    # path that can initialize a neural model after a cache miss.
    from .segmentation import analyze_views

    progress("AI required · no reusable analysis" if config.cache_mode == "reuse" else "Running AI")
    model = get_model()
    calls = model.inference_calls
    image, orientation = load_photo(path, photo.size, config)
    orientation = orientation if orientation in range(1, 9) else 1
    writer = None
    saved = False
    saved_bytes = 0
    warning = None
    try:
        composer = MaskComposer(image.size, class_ids, config)
        if key and config.save_analysis and config.cache_mode != "off":
            metadata = {
                "source": fingerprint,
                "analysis": analysis_settings(config),
                "orientation": orientation,
                "view_count": sum(len(stage) for stage in view_stages(image.size, config)),
                "producer_device": model.device,
                "producer_torch": str(model.torch.__version__),
            }
            try:
                writer = AnalysisWriter(
                    index, key, metadata, index.limit_bytes(config.cache_limit_gb)
                )
                writer.__enter__()
            except (OSError, CacheBusyError, MemoryError) as error:
                warning = str(error)
                writer = None
                LOG.warning("Analysis will not be saved: %s", error)

        compact = (
            CompactMasks(image.size, config)
            if writer and config.cache_format in {"compact", "all"}
            else None
        )

        def prepare_result(item):
            view, prediction = item
            score = prediction.score(class_ids, view)
            try:
                payload = (
                    (
                        compact.prepare(view, prediction)
                        if compact
                        else encode_prediction(prediction)
                    )
                    if writer
                    else None
                )
            except (OSError, MemoryError) as error:
                payload = OSError(str(error) or "Insufficient memory for compression")
            return view, score, payload

        views = analyze_views(image, model, config, progress)
        workers = view_workers(config) if model.device != "cpu" else 1
        for view, score, payload in ordered_map(prepare_result, views, workers):
            composer.merge(view, score)
            if writer:
                try:
                    if isinstance(payload, OSError):
                        raise payload
                    if compact:
                        compact.merge(view, payload)
                    else:
                        writer.append_payload(payload)
                except (OSError, CacheBusyError, MemoryError) as error:
                    warning = str(error)
                    writer.__exit__(None, None, None)
                    writer = None
                    LOG.warning("Analysis caching stopped; mask processing continues: %s", error)
        if source_stat(path) != before:
            raise ValueError("Source photo changed during analysis")
        if writer:
            try:
                if compact:
                    compact.save(writer, composer.mask)
                writer.commit()
                saved, saved_bytes = True, writer.bytes
            except (OSError, CacheBusyError, MemoryError) as error:
                warning = str(error)
                LOG.warning("Analysis cache commit failed; mask remains available: %s", error)
        progress("Expanding mask boundaries")
        mask, radius = composer.finish()
        return (
            mask,
            orientation,
            radius,
            {
                "cache_hit": False,
                "cache_saved": saved,
                "cache_bytes": saved_bytes,
                "cache_warning": warning,
                "model_calls": model.inference_calls - calls,
                "device": model.device,
                "batch_size": model.batch_size,
                "source_stat": before,
            },
        )
    finally:
        if writer:
            writer.__exit__(None, None, None)
        image.close()
