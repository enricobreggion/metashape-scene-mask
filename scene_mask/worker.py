"""Internal subprocess entry point; no Metashape or Qt imports."""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import time
from pathlib import Path

from . import __version__
from .cache_index import CacheIndex
from .config import Config
from .errors import is_resource_error
from .protocol import PROTOCOL_VERSION, Photo, read_json, write_json

LOG = logging.getLogger(__name__)


class StatusWriter:
    def __init__(self, directory: Path) -> None:
        self.path = directory / "status.json"
        self.last = float("-inf")
        self.sequence = 0
        self.photo_key = None
        self.model = None

    def update(self, message: str, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last < 0.25:
            return
        self.sequence += 1
        self.last = now
        write_json(
            self.path,
            {
                "sequence": self.sequence,
                "message": message,
                "camera_key": self.photo_key,
                "device": self.model.device if self.model else None,
                "batch_size": self.model.batch_size if self.model else None,
            },
        )


class ModelInitializationError(RuntimeError):
    pass


class ModelProvider:
    def __init__(self, config, status):
        self.config, self.status, self.model = config, status, None

    def get(self):
        if self.model is None:
            self.status.update("Loading scene segmentation model", force=True)
            try:
                import torch

                from .segmentation import Segmenter

                torch.set_num_threads(
                    self.config.cpu_threads or min(8, max(1, (os.cpu_count() or 1) - 1))
                )
                self.model = Segmenter(self.config)
            except Exception as error:
                raise ModelInitializationError(f"{type(error).__name__}: {error}") from error
        self.status.model = self.model
        return self.model


def process_photo(photo, provider, config, directory, status, cache_index):
    from .analysis import process_analysis
    from .imaging import save_mask

    mask, orientation, radius, details = process_analysis(
        photo, config, cache_index, provider.get, status.update
    )
    target = directory / f"mask-{photo.camera_key}.png"
    raw = directory / f"mask-{photo.camera_key}.raw" if config.operation == "xor" else None
    save_mask(mask, orientation, photo.size, target, raw_path=raw)
    result = {
        "mask": str(target),
        "expansion_radius": radius,
        **details,
        "torch_loaded": "torch" in sys.modules,
    }
    if raw is not None:
        result["raw_mask"] = str(raw)
    return result


def run(job_path: Path) -> int:
    job = read_json(job_path)
    if job.get("protocol") != PROTOCOL_VERSION:
        raise ValueError("Incompatible worker protocol")
    config = Config.from_dict(job["config"])
    photos = [Photo.from_dict(item) for item in job["photos"]]
    if not photos or len(photos) > config.worker_photo_limit:
        raise ValueError("Worker photo limit exceeded")
    directory = job_path.parent
    receipts = directory / "receipts"
    receipts.mkdir(exist_ok=True)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["HF_HOME"] = job["cache_directory"]
    if config.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    status = StatusWriter(directory)
    status.update("Checking reusable analyses", force=True)
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = config.max_image_pixels
    LOG.info(
        "Scene Mask %s; Python %s; cache mode=%s saving=%s",
        __version__,
        sys.version.split()[0],
        config.cache_mode,
        config.save_analysis,
    )
    provider = ModelProvider(config, status)
    cache_index = CacheIndex(Path(job["analysis_cache_directory"]))
    for photo in photos:
        started = time.monotonic()
        status.photo_key = photo.camera_key
        status.model = None
        status.update(f"Processing {photo.label}", force=True)
        receipt = {
            "protocol": PROTOCOL_VERSION,
            "attempt_id": job["attempt_id"],
            "photo": photo.to_dict(),
            "ok": False,
        }
        receipt["categories"] = list(config.categories)
        receipt["classes"] = list(config.selected_labels)
        retryable = False
        try:
            receipt.update(
                process_photo(photo, provider, config, directory, status, cache_index), ok=True
            )
        except ModelInitializationError:
            raise
        except Exception as error:
            LOG.exception("Photo failed: %s", photo.label)
            retryable = is_resource_error(error)
            receipt.update(error=f"{type(error).__name__}: {error}", retryable=retryable)
            error.__traceback__ = None
        # Release photo buffers BEFORE acknowledging readiness to the GUI.
        gc.collect()
        if provider.model is not None:
            provider.model.release_cache()
        receipt["seconds"] = round(time.monotonic() - started, 3)
        write_json(receipts / f"{photo.camera_key}.json", receipt)
        status.update("Waiting for Metashape to import the completed mask", force=True)
        LOG.info(
            "Photo ready: key=%s ok=%s seconds=%s",
            photo.camera_key,
            receipt["ok"],
            receipt["seconds"],
        )
        acknowledgement = sys.stdin.readline()
        if not acknowledgement:
            # Parent closed/crashed: never keep an orphaned GPU worker alive.
            return 0
        if acknowledgement.strip() != str(photo.camera_key):
            raise ValueError("Unexpected parent acknowledgement")
        if retryable:
            return 2  # A fresh process will retry on CPU; do not reuse damaged GPU state.
    status.update("Worker batch completed", force=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return run(args.job.resolve())
    except Exception as error:
        LOG.exception("Worker failed")
        try:
            write_json(
                args.job.resolve().parent / "fatal.json",
                {
                    "error": f"{type(error).__name__}: {error}",
                    "retryable": is_resource_error(error),
                },
            )
        except OSError:
            LOG.exception("Could not write worker failure report")
        return 1


if __name__ == "__main__":
    sys.exit(main())
