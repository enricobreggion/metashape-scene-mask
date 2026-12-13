"""Supervise disposable workers and commit each photo before processing the next."""

from __future__ import annotations

import logging
import os
import subprocess
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from .cache_index import CacheIndex, cache_key, candidate_keys, compact_key, source_fingerprint
from .config import Config
from .paths import analysis_cache_directory
from .protocol import (
    PROTOCOL_VERSION,
    Photo,
    contained_file,
    read_json,
    validate_receipt,
    write_json,
)


@dataclass
class RunSummary:
    total: int
    imported_keys: list[int] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    cancelled: bool = False
    worker_starts: int = 0
    worker_crashes: int = 0
    fatal_error: str | None = None
    cache_hits: int = 0
    ai_photos: int = 0
    cache_bytes_written: int = 0
    cache_saved: int = 0
    model_calls: int = 0
    cache_warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Ticket:
    photo: Photo
    retry: bool = False


def stop_process(process) -> None:
    """Always reap the child, including cancellation and callback exceptions."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)
    else:
        process.wait()
    if process.stdin is not None:
        try:
            process.stdin.close()
        except (BrokenPipeError, OSError):
            pass


def worker_environment():
    environment = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        environment.pop(key, None)
    environment["PYTHONUTF8"] = "1"
    return environment


class BatchRunner:
    def __init__(
        self,
        root: Path,
        python: Path,
        cache: Path,
        directory: Path,
        config: Config,
        logger: logging.Logger | None = None,
        command_factory: Callable[[Path], list[str]] | None = None,
        analysis_cache: Path | None = None,
    ) -> None:
        # Resolving an executable symlink can escape a venv and silently select
        # the system interpreter. Preserve the environment's entry-point path.
        self.root, self.python, self.cache = root.resolve(), python.absolute(), cache.resolve()
        self.directory, self.config = directory.resolve(), config
        self.log = logger or logging.getLogger(__name__)
        self.command_factory = command_factory
        self.force_cpu = False
        self.gpu_batch_size = config.gpu_batch_size
        self.analysis_cache = analysis_cache or analysis_cache_directory()

    def cache_first(self, photos, summary, progress, cancelled, pump):
        """Read pending hits before new analyses can evict them from a small cache."""
        index = CacheIndex(self.analysis_cache)
        if (
            self.config.cache_mode != "reuse"
            or not self.config.save_analysis
            or len(photos) < 2
            or not index.owned()
        ):
            return photos
        hits, missing = [], []

        def available(photo):
            try:
                fp = source_fingerprint(Path(photo.source), photo.size)
                full = cache_key(fp, self.config)
                for key in candidate_keys(full, self.config):
                    path = index.entry(key) / "manifest.json"
                    if not path.is_file() or path.is_symlink() or path.stat().st_size > 4 * 1024**2:
                        continue
                    if key == compact_key(full, self.config):
                        groups = read_json(path).get("selections")
                        if (
                            not isinstance(groups, list)
                            or list(self.config.selected_labels) not in groups
                        ):
                            continue
                    return True
                return False
            except (OSError, ValueError):
                return False

        with ThreadPoolExecutor(max_workers=1) as pool:
            for n, photo in enumerate(photos, 1):
                if cancelled():
                    summary.cancelled = True
                    return []
                progress(f"Checking cache {n}/{len(photos)} · {len(hits)} matches", summary)
                pump()
                task = pool.submit(available, photo)
                while not task.done():
                    try:
                        task.result(timeout=0.05)
                    except TimeoutError:
                        pump()
                (hits if task.result() else missing).append(photo)
        progress(f"Cache matches: {len(hits)} of {len(photos)}", summary)
        self.log.info("Cache candidates=%d missing=%d", len(hits), len(missing))
        return hits + missing

    def run(
        self,
        photos: list[Photo],
        on_ready: Callable,
        on_progress: Callable,
        cancelled: Callable[[], bool],
        pump_events: Callable[[], None] = lambda: None,
    ) -> RunSummary:
        if len({photo.camera_key for photo in photos}) != len(photos):
            raise ValueError("Duplicate cameras are not allowed")
        self.directory.mkdir(parents=True, exist_ok=True)
        summary = RunSummary(total=len(photos))
        ordered = self.cache_first(photos, summary, on_progress, cancelled, pump_events)
        pending = deque(Ticket(photo) for photo in ordered)
        imported = set()
        try:
            while pending and not summary.cancelled:
                pump_events()
                if cancelled():
                    summary.cancelled = True
                    break
                first = pending.popleft()
                config = replace(self.config, gpu_batch_size=self.gpu_batch_size)
                if first.retry or self.force_cpu:
                    config = replace(config, device="cpu", gpu_batch_size=1, worker_photo_limit=1)
                group = [first]
                while pending and len(group) < config.worker_photo_limit and not pending[0].retry:
                    group.append(pending.popleft())
                follow_up = self._attempt(
                    group, config, summary, imported, on_ready, on_progress, cancelled, pump_events
                )
                pending.extendleft(reversed(follow_up))
        except Exception as error:
            self.log.exception("Processing stopped; already imported masks are preserved")
            summary.fatal_error = f"{type(error).__name__}: {error}"
        return summary

    def _attempt(
        self, tickets, config, summary, imported, on_ready, on_progress, cancelled, pump_events
    ):
        attempt_id = uuid.uuid4().hex
        directory = self.directory / attempt_id
        directory.mkdir()
        job_path = directory / "job.json"
        write_json(
            job_path,
            {
                "protocol": PROTOCOL_VERSION,
                "attempt_id": attempt_id,
                "config": config.to_dict(),
                "cache_directory": str(self.cache),
                "analysis_cache_directory": str(self.analysis_cache.absolute()),
                "photos": [ticket.photo.to_dict() for ticket in tickets],
            },
        )
        command = (
            self.command_factory(job_path)
            if self.command_factory
            else [str(self.python), "-u", "-m", "scene_mask.worker", "--job", str(job_path)]
        )
        environment = worker_environment()
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        summary.worker_starts += 1
        self.log.info(
            "Worker %s: %s photos, device=%s batch=%s retry=%s",
            summary.worker_starts,
            len(tickets),
            config.device,
            config.gpu_batch_size,
            tickets[0].retry,
        )
        handled = set()
        follow_up = []
        resource_failure = False
        last_sequence = None
        last_activity = time.monotonic()
        timed_out = False
        process = None
        log_path = directory / "worker.log"

        def consume_receipts():
            nonlocal last_activity, resource_failure
            for ticket in tickets:
                if cancelled():
                    summary.cancelled = True
                    break
                photo = ticket.photo
                path = directory / "receipts" / f"{photo.camera_key}.json"
                if photo.camera_key in handled or not path.is_file():
                    continue
                receipt = read_json(path)
                mask = validate_receipt(receipt, attempt_id, photo, directory)
                if receipt.get("categories") != list(config.categories):
                    raise ValueError(
                        "Worker receipt does not match the selected masking categories"
                    )
                if mask is not None:
                    if receipt.get("classes") != list(config.selected_labels):
                        raise ValueError(
                            "Worker receipt does not match the selected semantic classes"
                        )
                    if photo.camera_key in imported:
                        raise RuntimeError("Refusing to import the same camera twice")
                    raw = None
                    if receipt.get("raw_mask"):
                        raw = contained_file(Path(receipt["raw_mask"]), directory)
                        if raw.stat().st_size != photo.size[0] * photo.size[1]:
                            raise ValueError("Raw mask size does not match the photo")
                    if config.operation == "xor" and raw is None:
                        raise ValueError("XOR receipt has no raw candidate mask")
                    on_ready(photo, mask, receipt)
                    imported.add(photo.camera_key)
                    summary.imported_keys.append(photo.camera_key)
                    summary.cache_hits += int(receipt.get("cache_hit") is True)
                    summary.ai_photos += int(receipt.get("model_calls", 0) > 0)
                    if receipt.get("cache_saved"):
                        summary.cache_bytes_written += receipt.get("cache_bytes", 0)
                    summary.cache_saved += int(receipt.get("cache_saved") is True)
                    summary.model_calls += int(receipt.get("model_calls", 0))
                    if receipt.get("cache_warning"):
                        summary.cache_warnings.append(f"{photo.label}: {receipt['cache_warning']}")
                    if raw is not None:
                        try:
                            raw.unlink()
                        except OSError:
                            self.log.warning("Temporary raw mask cleanup deferred: %s", raw)
                    try:
                        mask.unlink()
                    except OSError:
                        self.log.warning("Temporary mask cleanup deferred: %s", mask)
                else:
                    retryable = receipt.get("retryable") is True
                    resource_failure |= retryable
                    self._fail_or_retry(
                        ticket,
                        receipt.get("error", "Worker reported an error"),
                        retryable,
                        summary,
                        follow_up,
                    )
                handled.add(photo.camera_key)
                path.unlink()
                last_activity = time.monotonic()
                if process.poll() is None and process.stdin is not None:
                    try:
                        process.stdin.write(f"{photo.camera_key}\n")
                        process.stdin.flush()
                    except (BrokenPipeError, OSError):
                        pass  # The committed mask survives a crash before acknowledgement.

        try:
            with log_path.open("w", encoding="utf-8") as output:
                process = subprocess.Popen(
                    command,
                    cwd=self.root,
                    env=environment,
                    stdin=subprocess.PIPE,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    **flags,
                )
                on_progress(f"Starting worker {summary.worker_starts} ({config.device})", summary)
                while True:
                    pump_events()
                    if cancelled():
                        summary.cancelled = True
                        break
                    consume_receipts()
                    if summary.cancelled:
                        break
                    status_path = directory / "status.json"
                    if status_path.is_file():
                        status = read_json(status_path)
                        if status.get("sequence") != last_sequence:
                            last_sequence = status.get("sequence")
                            last_activity = time.monotonic()
                            hardware = ""
                            if status.get("device"):
                                hardware = f" | {status['device'].upper()} | batch {status.get('batch_size', 1)}"
                            on_progress(status.get("message", "Processing") + hardware, summary)
                    if process.poll() is not None:
                        consume_receipts()
                        break
                    if time.monotonic() - last_activity > config.worker_timeout_seconds:
                        timed_out = True
                        self.log.error("Worker timed out without a status update")
                        break
                    time.sleep(0.1)
        finally:
            if process is not None:
                stop_process(process)
            if log_path.is_file():
                with log_path.open("rb") as stream:
                    stream.seek(max(0, log_path.stat().st_size - 65_536))
                    self.log.info(
                        "Worker output:\n%s", stream.read().decode("utf-8", errors="replace")
                    )
        if summary.cancelled:
            return []
        fatal_path = directory / "fatal.json"
        if fatal_path.is_file():
            fatal = read_json(fatal_path)
            if (
                not fatal.get("retryable")
                or config.device == "cpu"
                or not config.retry_failed_photos
            ):
                raise RuntimeError(fatal.get("error", "Worker could not initialize"))
            self.force_cpu = True
            self.log.warning("Accelerator initialization failed; continuing with fresh CPU workers")
        missing = [ticket for ticket in tickets if ticket.photo.camera_key not in handled]
        if missing or process.returncode not in (0, 2):
            summary.worker_crashes += 1
            self.gpu_batch_size = 1
        for index, ticket in enumerate(missing):
            if resource_failure or (self.force_cpu and config.device != "cpu") or index > 0:
                # The worker waits for an acknowledgement after every photo;
                # later photos have not started and must not consume a retry.
                follow_up.append(ticket)
            else:
                reason = (
                    "Worker timed out"
                    if timed_out
                    else f"Worker exited before completing the photo (code {process.returncode})"
                )
                self._fail_or_retry(ticket, reason, True, summary, follow_up)
        on_progress("Batch finished", summary)
        return follow_up

    def _fail_or_retry(self, ticket, error, retryable, summary, follow_up):
        if retryable and self.config.retry_failed_photos and not ticket.retry:
            self.log.warning(
                "Retrying %s once in a fresh CPU worker: %s", ticket.photo.label, error
            )
            follow_up.append(Ticket(ticket.photo, retry=True))
        else:
            summary.failures.append(
                {
                    "camera_key": ticket.photo.camera_key,
                    "label": ticket.photo.label,
                    "error": str(error),
                }
            )
            self.log.error("Photo skipped: %s: %s", ticket.photo.label, error)
