"""Offline Full to All 150 conversion. Never opens a photo or loads a model."""

import shutil
import sys
from dataclasses import replace
from pathlib import Path

from .analysis_cache import AnalysisReader, AnalysisWriter
from .cache_index import (
    RESERVE_BYTES,
    CacheIndex,
    CacheStorageError,
    all_key,
    analysis_settings,
    cache_key,
)
from .categories import LABEL_MAP, class_ids_for_labels
from .compact import CompactMasks, unpack
from .config import Config
from .parallel import ordered_map, view_workers
from .predictions import MaskComposer, view_stages
from .protocol import read_json, write_json


class ConversionIndex(CacheIndex):
    """Conversion never evicts other entries, even at the quota boundary."""

    def make_room(self, needed, limit):
        stats = self.stats()
        if stats.bytes + stats.staged_bytes + needed > limit:
            raise CacheStorageError("Cache limit reached. Increase the limit before converting.")
        if shutil.disk_usage(self.root).free < RESERVE_BYTES + needed:
            raise CacheStorageError("Insufficient free disk space")


def verify(index, key, expected, size, remove_source=None, cancel=lambda: False):
    with AnalysisReader(index, key, expected) as result:
        labels = result.manifest.get("selections", [])
        if len(labels) != result.manifest["view_count"] or not all(
            [label] in labels for label in LABEL_MAP.values()
        ):
            raise ValueError("Incomplete All 150 entry")
        for pos, item in enumerate(result.manifest["views"]):
            if cancel():
                raise InterruptedError()
            if item != {"empty": True}:
                unpack(result.payload(pos), size)
        if remove_source:
            from .cache_index import FileLock

            with FileLock(index.root / ".budget.lock", timeout=2):
                if not index.owned() or not index.entry(key).is_dir():
                    raise CacheStorageError("Cache changed. Full entry retained.")
                if cancel():
                    raise InterruptedError()
                shutil.rmtree(index.entry(remove_source))
        return result.manifest["bytes"]


def convert_one(index, key, config, limit, remove, cancel):
    with AnalysisReader(index, key, {}) as reader:
        info = reader.manifest
        if "selections" in info:
            return "binary", 0
        settings = info["analysis"]
        cfg = replace(
            config,
            cache_format="all",
            tile_sizes=tuple(settings["tile_sizes"]),
            overlap=settings["overlap"],
            rotate_fine_tiles=settings["rotate_fine_tiles"],
        )
        source = info["source"]
        if settings != analysis_settings(cfg) or cache_key(source, cfg) != key:
            raise ValueError("Incompatible model or view settings")
        w, h = source["size"]
        orientation = info["orientation"]
        if (
            type(w) is not int
            or type(h) is not int
            or min(w, h) < 1
            or w * h > cfg.max_image_pixels
            or orientation not in range(1, 9)
        ):
            raise ValueError("Invalid cached geometry")
        size = (h, w) if orientation >= 5 else (w, h)
        expected = {k: info[k] for k in ("source", "analysis", "orientation")}
        target = all_key(key, cfg)
        state = "existing"
        if not index.entry(target).exists():
            views = [v for stage in view_stages(size, cfg) for v in stage]
            if len(views) != info["view_count"]:
                raise ValueError("Unexpected view count")
            masks = CompactMasks(size, cfg)
            composer = MaskComposer(size, class_ids_for_labels(LABEL_MAP, cfg.selected_labels), cfg)

            def process(pair):
                pos, view = pair
                prediction = reader.read(pos)
                return (
                    view,
                    prediction.score(composer.class_ids, view),
                    masks.prepare(view, prediction),
                )

            for view, score, tiles in ordered_map(process, enumerate(views), view_workers(cfg)):
                if cancel():
                    raise InterruptedError()
                composer.merge(view, score)
                masks.merge(view, tiles)
            with AnalysisWriter(index, target, dict(expected), limit) as writer:
                if index.entry(target).exists():
                    raise CacheStorageError("Destination changed during conversion")
                masks.save(writer, composer.mask)
                writer.commit()
            state = "converted"
        discard = remove and not cancel()
        amount = verify(index, target, expected, size, key if discard else None, cancel)
        if discard:
            state = "replaced"
    return state, amount


def run(root, config, remove=False, cancel=lambda: False, progress=lambda message: None):
    index = ConversionIndex(root)
    entries = [p.name for p, _, _ in index._entries()]
    limit = index.limit_bytes(config.cache_limit_gb)
    counts = dict(converted=0, existing=0, replaced=0, binary=0, failed=0, bytes=0, cancelled=False)
    for n, key in enumerate(entries, 1):
        if cancel():
            counts["cancelled"] = True
            break
        progress(
            f"Checking entry {n}/{len(entries)} · converted {counts['converted'] + counts['replaced']}"
        )
        try:
            state, amount = convert_one(index, key, config, limit, remove, cancel)
            counts[state] += 1
            counts["bytes"] += amount
        except InterruptedError:
            counts["cancelled"] = True
            break
        except Exception as error:
            counts["failed"] += 1
            counts["last_error"] = str(error)
    return counts


if __name__ == "__main__":
    job = read_json(Path(sys.argv[1]))
    folder = Path(sys.argv[1]).parent
    result = run(
        Path(job["root"]),
        Config.from_dict(job["config"]),
        job["remove"],
        lambda: (folder / "cancel").exists(),
        lambda msg: write_json(folder / "progress.json", {"message": msg}),
    )
    write_json(folder / "result.json", result)
