"""Standard-library cache bookkeeping shared by the GUI and worker."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .config import MODEL_ID, MODEL_REVISION, Config
from .protocol import read_json, write_json

GIB = 1024**3
RESERVE_BYTES = 512 * 1024**2
ANALYSIS_VERSION = 1
KEY_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class CacheBusyError(RuntimeError):
    pass


class CacheStorageError(OSError):
    pass


class FileLock:
    """One-byte Windows/POSIX advisory lock, automatically released on process exit."""

    def __init__(self, path: Path, timeout: float = 0):
        self.path, self.timeout, self.stream = path, timeout, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            stream.write(b"\0")
            stream.flush()
        started = time.monotonic()
        while True:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.stream = stream
                return self
            except OSError:
                if time.monotonic() - started >= self.timeout:
                    stream.close()
                    raise CacheBusyError("Analysis cache entry is in use") from None
                time.sleep(0.02)

    def __exit__(self, *_):
        if self.stream is not None:
            try:
                self.stream.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            finally:
                self.stream.close()
                self.stream = None


def analysis_settings(config: Config) -> dict:
    return {
        "analysis_version": ANALYSIS_VERSION,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "processor": "transformers-4.57.1",
        "tile_sizes": sorted(set(config.tile_sizes), reverse=True),
        "overlap": config.overlap,
        "rotate_fine_tiles": config.rotate_fine_tiles,
        "input_limit": 1280,
        "padding_color": [124, 116, 104],
    }


def source_fingerprint(source: Path, size: tuple[int, int]) -> dict:
    before = source.stat()
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("Source photo changed while its cache fingerprint was being read")
    return {"sha256": digest.hexdigest(), "file_bytes": after.st_size, "size": list(size)}


def cache_key(fingerprint: dict, config: Config) -> str:
    payload = {"source": fingerprint, "analysis": analysis_settings(config)}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass
class CacheStats:
    photos: int = 0
    bytes: int = 0
    staged_bytes: int = 0


class CacheIndex:
    def __init__(self, root: Path):
        self.root = root.expanduser().absolute()

    def owned(self) -> bool:
        try:
            path = self.root / ".scene-mask-cache.json"
            return (
                not path.is_symlink()
                and all(
                    not (self.root / name).is_symlink() for name in ("entries", "staging", ".locks")
                )
                and path.stat().st_size <= 512
                and read_json(path) == {"kind": "scene-mask-analysis", "version": 1}
            )
        except (OSError, ValueError):
            return False

    def ensure_root(self):
        self.root.mkdir(parents=True, exist_ok=True)
        if self.owned():
            return
        if any(path.name not in {".locks", ".budget.lock"} for path in self.root.iterdir()):
            raise CacheStorageError(
                "Select an empty folder or an existing Scene Mask analysis cache"
            )
        write_json(
            self.root / ".scene-mask-cache.json", {"kind": "scene-mask-analysis", "version": 1}
        )

    def entry(self, key: str) -> Path:
        if not KEY_PATTERN.fullmatch(key):
            raise ValueError("Invalid analysis cache key")
        return self.root / "entries" / key

    def lock(self, key: str, timeout: float = 0) -> FileLock:
        self.entry(key)
        if (self.root / ".locks").is_symlink():
            raise CacheStorageError("Cache lock directory must not be a symlink")
        return FileLock(self.root / ".locks" / f"{key}.lock", timeout)

    def _entries(self):
        if not self.owned():
            return
        for directory in (self.root / "entries").glob("*"):
            if (
                not directory.is_dir()
                or directory.is_symlink()
                or not KEY_PATTERN.fullmatch(directory.name)
            ):
                continue
            manifest = directory / "manifest.json"
            try:
                if manifest.stat().st_size > 4 * 1024**2:
                    raise ValueError("Analysis manifest is too large")
                info = read_json(manifest)
                amount = max(0, int(info["bytes"]))
                used = manifest.stat().st_mtime_ns
            except (OSError, ValueError, KeyError, TypeError):
                amount = sum(path.stat().st_size for path in directory.glob("*") if path.is_file())
                used = 0
            yield directory, amount, used

    def stats(self) -> CacheStats:
        result = CacheStats()
        if not self.owned():
            return result
        for _, amount, _ in self._entries():
            result.photos += 1
            result.bytes += amount
        for progress in (self.root / "staging").glob("*/progress.json"):
            try:
                result.staged_bytes += max(0, int(read_json(progress)["bytes"]))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return result

    def limit_bytes(self, limit_gb: float) -> int:
        if limit_gb:
            return int(limit_gb * GIB)
        existing = self.root
        while not existing.exists():
            if existing.parent == existing:
                raise CacheStorageError("The selected cache drive is unavailable")
            existing = existing.parent
        free = shutil.disk_usage(existing).free
        stats = self.stats()
        pool = max(0, free + stats.bytes + stats.staged_bytes - RESERVE_BYTES)
        return min(32 * GIB, pool // 2, max(0, pool - 3 * GIB))

    def cleanup_staging(self) -> None:
        for directory in (self.root / "staging").glob("*"):
            key = directory.name.split("-", 1)[0]
            if not KEY_PATTERN.fullmatch(key) or not directory.is_dir() or directory.is_symlink():
                continue
            try:
                with self.lock(key):
                    destination = self.entry(key)
                    if (directory / "manifest.json").is_file() and not destination.exists():
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        directory.replace(destination)
                    else:
                        shutil.rmtree(directory)
            except (CacheBusyError, OSError):
                pass

    def make_room(self, needed: int, limit: int) -> None:
        self.ensure_root()
        self.cleanup_staging()
        used = self.stats()
        total = used.bytes + used.staged_bytes
        if needed and used.staged_bytes + needed > limit:
            raise CacheStorageError("Staged analyses exceed the cache limit")
        if total + needed <= limit and shutil.disk_usage(self.root).free >= needed + RESERVE_BYTES:
            return
        for directory, amount, _ in sorted(self._entries(), key=lambda item: item[2]):
            if (
                total + needed <= limit
                and shutil.disk_usage(self.root).free >= needed + RESERVE_BYTES
            ):
                break
            try:
                with self.lock(directory.name):
                    shutil.rmtree(directory)
                    total -= amount
            except (CacheBusyError, OSError):
                continue
        if total + needed > limit:
            raise CacheStorageError("Analysis exceeds the cache limit or other entries are in use")
        if shutil.disk_usage(self.root).free < needed + RESERVE_BYTES:
            raise CacheStorageError("Insufficient free disk space for the analysis cache")

    def trim(self, limit: int) -> CacheStats:
        if not self.owned():
            return self.stats()
        with FileLock(self.root / ".budget.lock", timeout=2):
            self.make_room(0, limit)
        return self.stats()

    def clear(self) -> CacheStats:
        if not self.owned():
            return self.stats()
        with FileLock(self.root / ".budget.lock", timeout=2):
            for directory, _, _ in self._entries():
                try:
                    with self.lock(directory.name):
                        shutil.rmtree(directory)
                except (CacheBusyError, OSError):
                    pass
            for directory in (self.root / "staging").glob("*"):
                key = directory.name.split("-", 1)[0]
                if KEY_PATTERN.fullmatch(key) and directory.is_dir() and not directory.is_symlink():
                    try:
                        with self.lock(key):
                            shutil.rmtree(directory)
                    except (CacheBusyError, OSError):
                        pass
        return self.stats()

    def new_stage(self, key: str) -> Path:
        directory = self.root / "staging" / f"{key}-{uuid.uuid4().hex}"
        directory.mkdir(parents=True)
        write_json(directory / "progress.json", {"bytes": 0})
        return directory


def compact_key(full_key, config):
    values = [full_key, "binary-v1", config.global_threshold, config.mask_threshold]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def all_key(full_key, config):
    return hashlib.sha256(("all-v1:" + compact_key(full_key, config)).encode()).hexdigest()


def candidate_keys(full_key, config):
    compact = compact_key(full_key, config)
    all_classes = all_key(full_key, config)
    if config.cache_format == "all":
        return all_classes, full_key, compact
    return (compact, full_key) if config.cache_format == "compact" else (full_key, compact)
