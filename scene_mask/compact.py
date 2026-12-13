"""Lossless binary masks for exact selections at fixed score thresholds."""

import zlib

import numpy as np
from PIL import Image

from .analysis_cache import CorruptAnalysisError
from .categories import LABEL_MAP, SEMANTIC_GROUPS, class_ids_for_labels, group_labels
from .imaging import finish_mask
from .predictions import view_layout

PRESETS = tuple(tuple(sorted(group_labels(g))) for g in SEMANTIC_GROUPS[:-1])
EXTRAS = (
    tuple(sorted(PRESETS[0] + PRESETS[1])),
    ("person",),
    ("car",),
    ("pole",),
    ("streetlight",),
    ("car", "van"),
    ("building",),
)


def selections(config):
    singles = [(label,) for label in LABEL_MAP.values()] if config.cache_format == "all" else []
    return tuple(dict.fromkeys((config.selected_labels, *PRESETS, *EXTRAS, *singles)))


def read_mask(reader, config, size, all_classes=False):
    groups = reader.manifest.get("selections")
    if not isinstance(groups, list) or len(groups) != reader.manifest["view_count"]:
        raise CorruptAnalysisError("Invalid compact selection list")
    selected = list(config.selected_labels)
    if selected in groups:
        positions = [groups.index(selected)]
    elif all_classes and all([label] in groups for label in LABEL_MAP.values()):
        positions = [groups.index([label]) for label in selected]
    else:
        raise CorruptAnalysisError("Selection not in compact cache")
    width, height = size
    merged = np.zeros((height, (width + 7) // 8), np.uint8)
    for pos in positions:
        item = reader.manifest["views"][pos]
        if all_classes and item == {"empty": True}:
            continue
        merged |= unpack(reader.payload(pos), size)
    mask = np.unpackbits(merged, axis=1, count=width).view(bool)
    return finish_mask(mask, config)


def unpack(payload, size):
    width, height = size
    length = height * ((width + 7) // 8)
    decoder = zlib.decompressobj()
    try:
        packed = decoder.decompress(payload, length + 1)
    except zlib.error as exc:
        raise CorruptAnalysisError("Invalid binary mask") from exc
    if len(packed) != length or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise CorruptAnalysisError("Invalid compact mask length")
    bits = np.frombuffer(packed, np.uint8).reshape(height, -1)
    return bits


class CompactMasks:
    def __init__(self, size, config):
        self.size = size
        self.config = config
        self.labels = selections(config)
        self.ids = [class_ids_for_labels(LABEL_MAP, labels) for labels in self.labels[1:]]
        self.layers = [None] * len(self.ids)

    def prepare(self, view, prediction):
        threshold = self.config.global_threshold if view.global_view else self.config.mask_threshold
        result = []
        denominator = prediction.denominator()
        # The normalized score is a weighted mean of per-query class fractions.
        # Exclude only impossible hits, with a conservative FP32 rounding margin.
        totals = prediction.classes.sum(axis=1, dtype=np.float32)
        possible = (prediction.classes >= (threshold - 0.001) * totals[:, None]) & (
            totals[:, None] > 0
        )
        possible = possible.any(axis=0)
        for ids in self.ids:
            if len(ids) == 1 and threshold > 0.001 and not possible[ids[0]]:
                result.append(None)
                continue
            score = prediction.score(ids, view, denominator, threshold)
            if score is None:
                result.append(None)
                continue
            binary = score >= threshold
            result.append(np.packbits(binary, axis=1) if binary.any() else None)
        return result

    def merge(self, view, tiles):
        w, h = self.size
        x, y, right, bottom = view.box
        for i, tile in enumerate(tiles):
            if tile is None:
                continue
            if self.layers[i] is None:
                self.layers[i] = np.zeros((h, (w + 7) // 8), np.uint8)
            layer = self.layers[i]
            if view.global_view:
                width = view_layout(view)[2][0]
                with Image.fromarray(np.unpackbits(tile, axis=1, count=width)) as base:
                    with base.resize(self.size, Image.Resampling.NEAREST) as native:
                        layer[:] = np.packbits(np.asarray(native), axis=1)
            elif x % 8 == 0:
                layer[y:bottom, x // 8 : (right + 7) // 8] |= tile
            else:
                bits = np.unpackbits(tile, axis=1, count=right - x)
                padded = np.pad(bits, ((0, 0), (x % 8, 0)))
                layer[y:bottom, x // 8 : (right + 7) // 8] |= np.packbits(padded, axis=1)

    def save(self, writer, mask):
        writer.metadata["selections"] = [list(labels) for labels in self.labels]
        writer.metadata["view_count"] = len(self.labels)
        payloads = [zlib.compress(np.packbits(mask, axis=1), 3)]
        empty = None
        for layer in self.layers:
            if layer is None:
                if self.config.cache_format == "all":
                    payloads.append(None)
                    continue
                if empty is None:
                    empty = zlib.compress(bytes(mask.shape[0] * ((mask.shape[1] + 7) // 8)), 3)
                payloads.append(empty)
            else:
                payloads.append(zlib.compress(layer, 3))
        writer.reserve(
            16384
            + sum(
                ((len(data) + 4095) // 4096) * 4096 + 512 for data in payloads if data is not None
            )
        )
        for data in payloads:
            if data is None:
                writer.views.append({"empty": True})
            else:
                writer.write_payload(data)
