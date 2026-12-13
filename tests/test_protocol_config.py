import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scene_mask.config import Config
from scene_mask.protocol import contained_file, read_json, write_json


class ConfigTests(unittest.TestCase):
    def test_round_trip(self):
        self.assertEqual(Config.from_dict(json.loads(json.dumps(Config().to_dict()))), Config())

    def test_removed_options_are_not_silently_accepted(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            Config.from_dict({"recover_details": True})

    def test_non_finite_scores_and_bool_as_integer_are_rejected(self):
        for values in (
            {"overlap": float("nan")},
            {"vegetation_threshold": float("inf")},
            {"worker_photo_limit": True},
            {"gpu_batch_size": 16},
            {"tile_sizes": []},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config.from_dict(values)

    def test_invalid_analysis_and_class_options_are_rejected(self):
        for values in (
            {"cache_limit_gb": -1},
            {"cache_limit_gb": float("inf")},
            {"cache_limit_gb": True},
            {"save_analysis": 1},
            {"cache_mode": "unknown"},
            {"operation": "unknown"},
            {"classes": ["roof"]},
            {"classes": ["car", "car"]},
            {"classes": [], "categories": [], "operation": "subtract"},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config.from_dict(values)

    def test_direct_operations_allow_empty_classes_and_explicit_classes_override_presets(self):
        for operation in ("clear", "invert"):
            self.assertEqual(
                Config.from_dict({"categories": [], "operation": operation}).selected_labels, ()
            )
        self.assertEqual(Config.from_dict({"classes": ["car"]}).selected_labels, ("car",))


class ProtocolTests(unittest.TestCase):
    def test_output_cannot_escape_job_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inside = root / "job"
            inside.mkdir()
            outside = root / "secret"
            outside.write_text("private")
            with self.assertRaises(ValueError):
                contained_file(outside, inside)

    def test_atomic_writer_retries_short_windows_sharing_conflicts(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "status.json"
            real_replace = __import__("os").replace
            calls = []

            def replace(source, target):
                calls.append(target)
                if len(calls) < 3:
                    raise PermissionError("Injected Windows sharing conflict")
                return real_replace(source, target)

            with patch("scene_mask.protocol.os.replace", side_effect=replace):
                write_json(path, {"complete": True})
            self.assertEqual(len(calls), 3)
            self.assertEqual(read_json(path), {"complete": True})
            self.assertFalse(path.with_suffix(".json.tmp").exists())
