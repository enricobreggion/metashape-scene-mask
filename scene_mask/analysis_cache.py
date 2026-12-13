"""Lossless FP32 query archive. No pickle and bounded decompression allocations."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import zlib

import numpy as np

from .cache_index import ANALYSIS_VERSION, CacheIndex, CacheStorageError, FileLock
from .predictions import RawPrediction
from .protocol import read_json, write_json

HEADER = struct.Struct("<8s6I")
MAGIC = b"SMSCORE1"
MAX_BYTES = 64 * 1024**2


class CorruptAnalysisError(ValueError):
    pass


class MissingAnalysisError(ValueError):
    pass


def _shuffle(array):
    little = np.ascontiguousarray(array, dtype="<f4")
    return little.view(np.uint8).reshape(-1, 4).T.copy().tobytes()


def encode_prediction(prediction: RawPrediction) -> bytes:
    q, classes = prediction.classes.shape
    _, height, width = prediction.masks.shape
    if (
        not 1 <= q <= 256
        or not 1 <= height <= 512
        or not 1 <= width <= 512
        or prediction.classes.nbytes + prediction.masks.nbytes > MAX_BYTES
    ):
        raise CacheStorageError("Prediction exceeds archive view size limit")
    first = zlib.compress(_shuffle(prediction.classes), level=1)
    second = zlib.compress(_shuffle(prediction.masks), level=1)
    return HEADER.pack(MAGIC, q, classes, height, width, len(first), len(second)) + first + second


def _inflate(payload: bytes, shape: tuple[int, ...]):
    size = int(np.prod(shape)) * 4
    decoder = zlib.decompressobj()
    data = decoder.decompress(payload, size + 1)
    if len(data) != size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise CorruptAnalysisError("Invalid or oversized prediction payload")
    return (
        np.frombuffer(data, np.uint8).reshape(4, -1).T.copy().reshape(-1).view("<f4").reshape(shape)
    )


def decode_prediction(payload: bytes) -> RawPrediction:
    try:
        if len(payload) < HEADER.size or len(payload) > MAX_BYTES + HEADER.size:
            raise CorruptAnalysisError("Invalid prediction file size")
        magic, q, classes, height, width, first, second = HEADER.unpack_from(payload)
        if (
            magic != MAGIC
            or not 1 <= q <= 256
            or classes != 150
            or not 1 <= height <= 512
            or not 1 <= width <= 512
            or (q * classes + q * height * width) * 4 > MAX_BYTES
            or first + second + HEADER.size != len(payload)
        ):
            raise CorruptAnalysisError("Invalid prediction header")
        split = HEADER.size + first
        return RawPrediction(
            _inflate(payload[HEADER.size : split], (q, classes)),
            _inflate(payload[split:], (q, height, width)),
        )
    except (ValueError, zlib.error, struct.error) as error:
        raise CorruptAnalysisError(str(error)) from error


class AnalysisReader:
    def __init__(self, index: CacheIndex, key: str, expected: dict):
        self.index, self.key, self.expected = index, key, expected
        self.lock = None
        self.directory = index.entry(key)

    def __enter__(self):
        if not self.index.owned():
            raise MissingAnalysisError("No valid Scene Mask analysis cache exists in this folder")
        if not self.directory.is_dir():
            with FileLock(self.index.root / ".budget.lock", timeout=2):
                self.index.cleanup_staging()
            if not self.directory.is_dir():
                raise MissingAnalysisError(
                    "No saved analysis matches this photo and analysis settings"
                )
        self.lock = self.index.lock(self.key, timeout=2)
        self.lock.__enter__()
        try:
            if self.directory.is_symlink():
                raise CorruptAnalysisError("Cache entry must not be a symlink")
            manifest = self.directory / "manifest.json"
            if manifest.is_symlink() or manifest.stat().st_size > 4 * 1024**2:
                raise CorruptAnalysisError("Invalid analysis manifest file")
            self.manifest = read_json(manifest)
            if not isinstance(self.manifest, dict):
                raise CorruptAnalysisError("Analysis manifest must be an object")
            if (
                self.manifest.get("analysis_version") != ANALYSIS_VERSION
                or self.manifest.get("key") != self.key
            ):
                raise CorruptAnalysisError("Incompatible analysis archive")
            for name, value in self.expected.items():
                if self.manifest.get(name) != value:
                    raise CorruptAnalysisError("Analysis archive metadata mismatch: " + name)
            if self.manifest.get("complete") is not True:
                raise CorruptAnalysisError("Analysis archive is incomplete")
            if (
                not isinstance(self.manifest.get("views"), list)
                or type(self.manifest.get("view_count")) is not int
                or self.manifest["view_count"] < 1
                or len(self.manifest["views"]) != self.manifest["view_count"]
                or type(self.manifest.get("bytes")) is not int
                or self.manifest["bytes"] < 0
            ):
                raise CorruptAnalysisError("Analysis view count mismatch")
            return self
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.lock.__exit__(None, None, None)
            self.lock = None
            raise CorruptAnalysisError(str(error)) from error

    def read(self, index: int) -> RawPrediction:
        return decode_prediction(self.payload(index))

    def payload(self, index: int) -> bytes:
        try:
            item = self.manifest["views"][index]
            path = self.directory / f"{index:05d}.smc"
            if (
                path.is_symlink()
                or path.stat().st_size != item["bytes"]
                or item["bytes"] > MAX_BYTES + HEADER.size
            ):
                raise CorruptAnalysisError("Analysis view size mismatch")
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise CorruptAnalysisError("Analysis view checksum mismatch")
            return payload
        except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
            raise CorruptAnalysisError(str(error)) from error

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                try:
                    os.utime(self.directory / "manifest.json", None)
                except OSError:
                    pass
        finally:
            if self.lock:
                self.lock.__exit__(exc_type, exc, traceback)
                self.lock = None


class AnalysisWriter:
    def __init__(self, index: CacheIndex, key: str, metadata: dict, limit: int):
        self.index, self.key, self.metadata, self.limit = index, key, metadata, limit
        self.directory = None
        self.lock = None
        self.views = []
        self.bytes = 0
        self.committed = False
        self.credit = 0

    def __enter__(self):
        self.lock = self.index.lock(self.key, timeout=0)
        self.lock.__enter__()
        try:
            with FileLock(self.index.root / ".budget.lock", timeout=2):
                self.index.ensure_root()
                self.directory = self.index.new_stage(self.key)
                self.index.make_room(4096, self.limit)
                self.bytes = 4096
                write_json(self.directory / "progress.json", {"bytes": self.bytes})
            return self
        except Exception:
            if self.directory is not None:
                shutil.rmtree(self.directory, ignore_errors=True)
            self.lock.__exit__(None, None, None)
            self.lock = None
            raise

    def append(self, prediction: RawPrediction):
        self.append_payload(encode_prediction(prediction))

    def reserve(self, needed):
        with FileLock(self.index.root / ".budget.lock", timeout=2):
            self.index.make_room(needed, self.limit)
            self.bytes += needed
            write_json(self.directory / "progress.json", {"bytes": self.bytes})

    def append_payload(self, payload):
        # Reserve several full views at once to avoid scanning large caches per tile.
        needed = len(payload) + 512
        if self.credit < needed:
            exact = needed - self.credit
            remaining = self.metadata["view_count"] - len(self.views)
            block = min(32 * 1024**2, needed * remaining)
            extra = max(exact, min(block, self.limit - self.bytes))
            if extra > exact:
                from .cache_index import RESERVE_BYTES

                extra = max(
                    exact, min(extra, shutil.disk_usage(self.index.root).free - RESERVE_BYTES)
                )
            self.reserve(extra)
            self.credit += extra
        self.credit -= needed
        self.write_payload(payload)

    def write_payload(self, payload):
        target = self.directory / f"{len(self.views):05d}.smc"
        target.write_bytes(payload)
        self.views.append({"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})

    def commit(self):
        if len(self.views) != self.metadata["view_count"]:
            raise CacheStorageError("Cannot commit an incomplete analysis")
        self.bytes -= self.credit
        self.credit = 0
        manifest = {
            **self.metadata,
            "analysis_version": ANALYSIS_VERSION,
            "key": self.key,
            "complete": True,
            "views": self.views,
            "bytes": self.bytes,
        }
        write_json(self.directory / "manifest.json", manifest)
        destination = self.index.entry(self.key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # The key lock excludes readers; the complete staged archive is recoverable
        # if a worker exits between replacing the old directory and renaming it.
        with FileLock(self.index.root / ".budget.lock", timeout=2):
            previous = None
            if destination.exists():
                previous = self.directory.with_name(self.directory.name + "-previous")
                destination.replace(previous)
            try:
                self.directory.replace(destination)
            except OSError:
                if previous is not None:
                    previous.replace(destination)
                raise
            self.committed = True
            if previous is not None:
                shutil.rmtree(previous, ignore_errors=True)
            (destination / "progress.json").unlink(missing_ok=True)

    def __exit__(self, *_):
        try:
            if not self.committed and self.directory is not None:
                shutil.rmtree(self.directory, ignore_errors=True)
        finally:
            if self.lock:
                self.lock.__exit__(None, None, None)
                self.lock = None
