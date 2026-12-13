"""Recovery tests use real child processes and temporary synthetic masks."""

import itertools
import logging
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scene_mask.config import Config
from scene_mask.protocol import Photo, read_json
from scene_mask.runner import BatchRunner

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests/support/fake_worker.py"


class RunnerTests(unittest.TestCase):
    def test_virtual_environment_executable_symlink_is_preserved(self):
        with tempfile.TemporaryDirectory(prefix="scene mask tést ") as temporary:
            root = Path(temporary)
            entry = root / "venv-python"
            try:
                entry.symlink_to(sys.executable)
            except OSError:
                self.skipTest("Executable symlinks are unavailable on this system")
            runner = BatchRunner(ROOT, entry, root / "cache", root / "jobs", Config())
            self.assertEqual(runner.python, entry.absolute())
            self.assertNotEqual(runner.python, entry.resolve())

    def run_photos(self, labels, config=None, callback=None, cancel=None, clock=None):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            photos = [
                Photo(index, label, str(directory / f"{index}.jpg"), (3, 2))
                for index, label in enumerate(labels)
            ]
            logger = logging.Logger("test-runner")
            logger.addHandler(logging.NullHandler())
            runner = BatchRunner(
                ROOT,
                Path(sys.executable),
                directory / "cache",
                directory / "jobs",
                config or Config(),
                logger,
                lambda job: [sys.executable, "-u", str(FAKE), "--job", str(job)],
            )
            seen = []

            def commit(photo, mask, receipt):
                self.assertTrue(mask.is_file())
                self.assertEqual(photo.to_dict(), receipt["photo"])
                # The previous committed mask must already have been deleted.
                self.assertEqual(len(list((directory / "jobs").glob("*/mask-*.png"))), 1)
                if callback:
                    callback(photo)
                seen.append(photo.camera_key)

            if clock:
                with patch("scene_mask.runner.time.monotonic", side_effect=clock):
                    summary = runner.run(photos, commit, lambda *_: None, cancel or (lambda: False))
            else:
                summary = runner.run(photos, commit, lambda *_: None, cancel or (lambda: False))
            manifests = [read_json(path) for path in (directory / "jobs").glob("*/job.json")]
            if not summary.fatal_error and not summary.cancelled:
                self.assertFalse(list((directory / "jobs").glob("*/mask-*.png")))
            return summary, seen, manifests

    def test_many_photos_rotate_workers_and_delete_masks_immediately(self):
        summary, seen, manifests = self.run_photos(["ok"] * 97)
        self.assertIsNone(summary.fatal_error)
        self.assertEqual(seen, list(range(97)))
        self.assertEqual(summary.worker_starts, 25)
        self.assertTrue(all(len(job["photos"]) <= 4 for job in manifests))
        self.assertEqual(len(summary.imported_keys), 97)

    def test_crash_retries_only_interrupted_photo_and_keeps_previous_imports(self):
        summary, seen, manifests = self.run_photos(["ok", "crash-once", "ok", "ok", "ok"])
        self.assertIsNone(summary.fatal_error)
        self.assertEqual(seen, list(range(5)))
        cpu = [job for job in manifests if job["config"]["device"] == "cpu"]
        self.assertEqual(len(cpu), 1)
        self.assertEqual([photo["camera_key"] for photo in cpu[0]["photos"]], [1])
        self.assertFalse(summary.failures)

    def test_permanent_crash_has_one_retry_and_remaining_photos_continue(self):
        summary, seen, _ = self.run_photos(["ok", "crash-always", "ok"])
        self.assertEqual(seen, [0, 2])
        self.assertEqual(len(summary.failures), 1)
        self.assertEqual(summary.failures[0]["camera_key"], 1)
        self.assertLessEqual(summary.worker_starts, 4)

    def test_resource_error_retries_once_on_cpu(self):
        summary, seen, _ = self.run_photos(["resource-once", "ok", "ok"])
        self.assertEqual(seen, [0, 1, 2])
        self.assertFalse(summary.failures)

    def test_invalid_photo_does_not_trigger_hardware_retry(self):
        summary, seen, manifests = self.run_photos(["ok", "invalid", "ok"])
        self.assertEqual(seen, [0, 2])
        self.assertEqual(len(summary.failures), 1)
        self.assertEqual(len(manifests), 1)

    def test_retry_can_be_disabled(self):
        summary, seen, manifests = self.run_photos(
            ["crash-always", "ok"], replace(Config(), retry_failed_photos=False)
        )
        self.assertEqual(seen, [1])
        self.assertEqual(len(summary.failures), 1)
        self.assertFalse(any(job["config"]["device"] == "cpu" for job in manifests))

    def test_cancel_keeps_imported_masks_and_reaps_worker(self):
        committed = []
        summary, seen, _ = self.run_photos(
            ["ok"] * 20,
            callback=lambda photo: committed.append(photo.camera_key),
            cancel=lambda: bool(committed),
        )
        self.assertTrue(summary.cancelled)
        self.assertEqual(seen, [0])
        self.assertEqual(summary.imported_keys, [0])

    def test_import_exception_stops_run_but_keeps_earlier_commits(self):
        def fail_second(photo):
            if photo.camera_key == 1:
                raise RuntimeError("Injected import failure")

        summary, seen, _ = self.run_photos(["ok"] * 5, callback=fail_second)
        self.assertEqual(seen, [0])
        self.assertIn("Injected import failure", summary.fatal_error)

    def test_wrong_mask_dimensions_are_rejected(self):
        summary, seen, _ = self.run_photos(["wrong-size", "ok"])
        self.assertFalse(seen)
        self.assertIn("dimensions", summary.fatal_error)

    def test_worker_cannot_import_a_different_category_selection(self):
        summary, seen, _ = self.run_photos(["wrong-categories", "ok"])
        self.assertFalse(seen)
        self.assertIn("selected masking categories", summary.fatal_error)

    def test_model_initialization_error_is_fatal(self):
        summary, seen, manifests = self.run_photos(["fatal"] * 10)
        self.assertFalse(seen)
        self.assertEqual(len(manifests), 1)
        self.assertIn("Model cache unavailable", summary.fatal_error)

    def test_timeout_stops_worker_and_does_not_retry_forever(self):
        summary, seen, _ = self.run_photos(
            ["hang"], replace(Config(), worker_timeout_seconds=60), clock=itertools.count(0, 61)
        )
        self.assertFalse(seen)
        self.assertEqual(summary.worker_starts, 2)
        self.assertEqual(len(summary.failures), 1)

    def test_cpu_crash_after_accelerator_init_failure_is_bounded(self):
        summary, seen, jobs = self.run_photos(["fallback-crash", "ok"], clock=None)
        self.assertEqual(seen, [1])
        self.assertEqual(len(summary.failures), 1)
        self.assertLessEqual(len(jobs), 4)


if __name__ == "__main__":
    unittest.main()
