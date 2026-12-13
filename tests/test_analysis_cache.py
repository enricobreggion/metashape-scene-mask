import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from scene_mask.analysis import process_analysis
from scene_mask.analysis_cache import (
    HEADER,
    MAGIC,
    CorruptAnalysisError,
    MissingAnalysisError,
    decode_prediction,
    encode_prediction,
)
from scene_mask.cache_index import GIB, RESERVE_BYTES, CacheIndex, cache_key, source_fingerprint
from scene_mask.categories import LABEL_MAP
from scene_mask.config import Config
from scene_mask.predictions import RawPrediction
from scene_mask.protocol import Photo


def prediction():
    classes = np.zeros((2, 150), np.float32)
    classes[0, 4], classes[0, 12] = 0.8, 0.2
    classes[1, 20], classes[1, 1] = 0.6, 0.4
    masks = np.array([[[0.9, 0.8, 0.1, 0.1]] * 4, [[0.1, 0.1, 0.9, 0.8]] * 4], np.float32)
    return RawPrediction(classes, masks)


class FakeModel:
    batch_size = 1
    device = "cpu"
    torch = SimpleNamespace(__version__="test")

    def __init__(self):
        self.inference_calls = 0

    def prepare(self, image):
        return image.size

    def predict_many(self, items):
        self.inference_calls += 1
        return [prediction() for _ in items]


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "photo.png"
        Image.new("RGB", (12, 8), (20, 120, 40)).save(self.source)
        self.photo = Photo(1, "photo", str(self.source), (12, 8))
        self.config = replace(Config(), cache_format="full", expand_pixels=0, preprocess_workers=0)
        self.index = CacheIndex(self.root / "analysis")

    def tearDown(self):
        self.temp.cleanup()

    def analyze(self, config=None, model=None):
        value = model or FakeModel()
        return process_analysis(
            self.photo, config or self.config, self.index, lambda: value, lambda _: None
        )

    def test_float32_archive_round_trip_is_bit_exact(self):
        original = prediction()
        restored = decode_prediction(encode_prediction(original))
        self.assertEqual(original.classes.tobytes(), restored.classes.tobytes())
        self.assertEqual(original.masks.tobytes(), restored.masks.tobytes())
        with self.assertRaises(CorruptAnalysisError):
            decode_prediction(encode_prediction(original)[:-2])

    def test_replay_is_identical_and_does_not_initialize_model(self):
        first, _, _, details = self.analyze()
        self.assertTrue(details["cache_saved"])

        def forbidden():
            raise AssertionError("A cache hit must not initialize a neural model")

        second, _, _, replay = process_analysis(
            self.photo, self.config, self.index, forbidden, lambda _: None
        )
        np.testing.assert_array_equal(first, second)
        self.assertTrue(replay["cache_hit"])
        self.assertEqual(replay["model_calls"], 0)

    def test_replay_can_change_classes_threshold_and_expansion(self):
        self.analyze()
        config = replace(
            self.config,
            classes=("car", "person"),
            categories=(),
            mask_threshold=0.25,
            expand_pixels=1,
        )
        cached = self.analyze(config)
        fresh = self.analyze(replace(config, cache_mode="off"))
        np.testing.assert_array_equal(cached[0], fresh[0])
        self.assertTrue(cached[3]["cache_hit"])

    def test_save_off_does_not_create_archive_but_existing_cache_can_be_read(self):
        self.analyze(replace(self.config, save_analysis=False))
        self.assertEqual(self.index.stats().photos, 0)
        self.analyze()
        result = self.analyze(replace(self.config, save_analysis=False))
        self.assertTrue(result[3]["cache_hit"])

    def test_fingerprint_ignores_path_and_selection_but_detects_photo_and_view_changes(self):
        fp = source_fingerprint(self.source, self.photo.size)
        key = cache_key(fp, self.config)
        self.assertEqual(
            key, cache_key(fp, replace(self.config, classes=("car",), mask_threshold=0.1))
        )
        self.assertNotEqual(key, cache_key(fp, replace(self.config, overlap=0.3)))
        moved = self.root / "renamed.png"
        moved.write_bytes(self.source.read_bytes())
        self.assertEqual(key, cache_key(source_fingerprint(moved, self.photo.size), self.config))
        Image.new("RGB", (12, 8), (200, 30, 30)).save(self.source)
        self.assertNotEqual(
            key, cache_key(source_fingerprint(self.source, self.photo.size), self.config)
        )

    def test_cache_only_miss_never_calls_model(self):
        def forbidden():
            raise AssertionError("No AI is permitted in cached-only mode")

        with self.assertRaises(MissingAnalysisError):
            process_analysis(
                self.photo,
                replace(self.config, cache_mode="only"),
                self.index,
                forbidden,
                lambda _: None,
            )

    def test_corrupt_archive_is_recomputed_or_rejected_in_cache_only_mode(self):
        self.analyze()
        entry = next((self.index.root / "entries").iterdir())
        (entry / "00000.smc").write_bytes(b"corrupt")
        with self.assertRaises(MissingAnalysisError):
            self.analyze(replace(self.config, cache_mode="only"))
        result = self.analyze()
        self.assertFalse(result[3]["cache_hit"])
        self.assertTrue(result[3]["cache_saved"])

    def test_clear_skips_pinned_entries_and_never_touches_unknown_folders(self):
        self.analyze()
        key = next((self.index.root / "entries").iterdir()).name
        with self.index.lock(key):
            self.assertEqual(self.index.clear().photos, 1)
        self.assertEqual(self.index.clear().photos, 0)
        unknown = self.root / "private"
        unknown.mkdir()
        (unknown / "notes.txt").write_text("private")
        CacheIndex(unknown).clear()
        self.assertTrue((unknown / "notes.txt").exists())

    def test_tiny_limit_aborts_caching_without_losing_mask(self):
        result = self.analyze(replace(self.config, cache_limit_gb=1e-10))
        self.assertEqual(result[0].shape, (8, 12))
        self.assertFalse(result[3]["cache_saved"])
        self.assertTrue(result[3]["cache_warning"])

    def test_hierarchy_covers_all_labels_once(self):
        from scene_mask.categories import SEMANTIC_GROUPS, group_labels

        labels = [label for group in SEMANTIC_GROUPS for label in group_labels(group)]
        self.assertEqual(set(labels), set(LABEL_MAP.values()))
        self.assertEqual(len(labels), len(set(labels)))

    def test_automatic_and_custom_disk_limits(self):
        self.analyze()
        with patch(
            "scene_mask.cache_index.shutil.disk_usage",
            return_value=SimpleNamespace(free=40 * GIB + RESERVE_BYTES),
        ):
            self.assertEqual(self.index.limit_bytes(0), (40 * GIB + self.index.stats().bytes) // 2)
            self.assertEqual(self.index.limit_bytes(0.25), GIB // 4)
        with patch(
            "scene_mask.cache_index.shutil.disk_usage", return_value=SimpleNamespace(free=500 * GIB)
        ):
            self.assertEqual(self.index.limit_bytes(0), 32 * GIB)

    def test_lru_eviction_preserves_active_entries(self):
        from scene_mask.protocol import read_json

        keys = []
        for value in (20, 40, 60):
            Image.new("RGB", (12, 8), (value, 120, 40)).save(self.source)
            self.analyze()
            keys.append(cache_key(source_fingerprint(self.source, self.photo.size), self.config))
        for position, key in enumerate(keys, 1):
            os.utime(
                self.index.entry(key) / "manifest.json", ns=(position * 10**9, position * 10**9)
            )
        middle_bytes = read_json(self.index.entry(keys[1]) / "manifest.json")["bytes"]
        total = self.index.stats().bytes
        with self.index.lock(keys[0]):
            self.index.trim(total - middle_bytes)
        self.assertTrue(self.index.entry(keys[0]).exists())
        self.assertFalse(self.index.entry(keys[1]).exists())
        self.assertTrue(self.index.entry(keys[2]).exists())
        newest_bytes = read_json(self.index.entry(keys[2]) / "manifest.json")["bytes"]
        self.index.trim(newest_bytes)
        self.assertFalse(self.index.entry(keys[0]).exists())
        self.assertTrue(self.index.entry(keys[2]).exists())

    def test_complete_orphan_is_recovered_and_incomplete_stage_is_removed(self):
        self.analyze()
        key = cache_key(source_fingerprint(self.source, self.photo.size), self.config)
        self.index.entry(key).replace(self.index.root / "staging" / (key + "-orphan"))
        partial = self.index.new_stage("f" * 64)
        (partial / "partial.smc").write_bytes(b"incomplete")
        result = self.analyze(replace(self.config, cache_mode="only"))
        self.assertTrue(result[3]["cache_hit"])
        self.assertFalse(partial.exists())

    def test_malformed_manifest_and_oversized_header_are_rejected(self):
        self.analyze()
        key = cache_key(source_fingerprint(self.source, self.photo.size), self.config)
        (self.index.entry(key) / "manifest.json").write_text("null")
        with self.assertRaises(MissingAnalysisError):
            self.analyze(replace(self.config, cache_mode="only"))
        self.assertTrue(self.analyze()[3]["cache_saved"])
        with self.assertRaises(CorruptAnalysisError):
            decode_prediction(HEADER.pack(MAGIC, 256, 150, 512, 512, 0, 0))

    def test_cache_preserves_all_exif_orientation_variants(self):
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                with Image.new("RGB", (12, 8), (20, 120, 40)) as image:
                    exif = Image.Exif()
                    exif[274] = orientation
                    image.save(self.source, exif=exif)
                fresh = self.analyze()
                replay = self.analyze(replace(self.config, cache_mode="only"))
                np.testing.assert_array_equal(fresh[0], replay[0])
                self.assertEqual(fresh[1], orientation)
                self.assertEqual(replay[1], orientation)
                self.assertTrue(replay[3]["cache_hit"])

    def test_existing_hits_run_before_missing_photos_even_after_class_change(self):
        from scene_mask.runner import BatchRunner, RunSummary

        self.analyze()
        missing = self.root / "other.png"
        Image.new("RGB", self.photo.size, "blue").save(missing)
        other = Photo(2, "other", str(missing), self.photo.size)
        runner = BatchRunner(
            self.root,
            self.root / "python",
            self.root,
            self.root,
            replace(self.config, classes=("building",)),
            analysis_cache=self.index.root,
        )
        ordered = runner.cache_first(
            [other, self.photo], RunSummary(2), lambda *_: None, lambda: False, lambda: None
        )
        self.assertEqual(ordered, [self.photo, other])

    def test_serial_and_parallel_replay_are_identical(self):
        self.analyze()
        with patch("scene_mask.parallel.os.cpu_count", return_value=12):
            fast = self.analyze(replace(self.config, preprocess_workers=1))
            safe = self.analyze(replace(self.config, preprocess_workers=1, gpu_batch_size=1))
        np.testing.assert_array_equal(fast[0], safe[0])
        self.assertTrue(fast[3]["cache_hit"] and safe[3]["cache_hit"])

    def test_compact_exact_groups_and_expansion_with_unaligned_tiles(self):
        from scene_mask.categories import SEMANTIC_GROUPS, group_labels
        from scene_mask.compact import selections

        self.photo = Photo(1, "photo", str(self.source), (393, 71))
        Image.new("RGB", self.photo.size).save(self.source)
        cfg = replace(
            self.config,
            cache_format="compact",
            tile_sizes=(384,),
            classes=("car", "tree"),
            mask_threshold=0.25,
        )
        first = self.analyze(cfg)
        self.assertTrue(first[3]["cache_saved"])
        for labels in selections(cfg):
            tune = replace(cfg, classes=labels, expand_pixels=4, cache_mode="only")
            replay = self.analyze(tune)
            fresh = self.analyze(replace(tune, cache_mode="off"))
            np.testing.assert_array_equal(replay[0], fresh[0])
            self.assertEqual(replay[3]["model_calls"], 0)
        self.assertIn(tuple(sorted(group_labels(SEMANTIC_GROUPS[1]))), selections(cfg))
        for changed in [
            replace(cfg, classes=("house", "animal")),
            replace(cfg, global_threshold=0.31),
        ]:
            with self.assertRaises(MissingAnalysisError):
                self.analyze(replace(changed, cache_mode="only"))

    def test_compact_reads_existing_full_and_rejects_corruption(self):
        self.analyze()
        cfg = replace(
            self.config, cache_format="compact", cache_mode="only", classes=("house", "animal")
        )
        self.assertTrue(self.analyze(cfg)[3]["cache_hit"])
        self.index.clear()
        self.analyze(replace(cfg, cache_mode="reuse"))
        entry = next((self.index.root / "entries").iterdir())
        (entry / "00000.smc").write_bytes(b"corrupt")
        with self.assertRaises(MissingAnalysisError):
            self.analyze(cfg)

    def test_all_150_individual_masks_and_unseen_union_without_model(self):
        from scene_mask.categories import ALL_LABELS
        from scene_mask.imaging import finish_mask

        cfg = replace(self.config, cache_format="all", mask_threshold=0.3, global_threshold=0.3)
        initial = self.analyze(cfg)
        self.assertTrue(initial[3]["cache_saved"])

        def replay(labels, expand=0):
            settings = replace(cfg, classes=tuple(labels), cache_mode="only", expand_pixels=expand)

            def forbidden():
                self.fail("Replay started AI")

            return process_analysis(self.photo, settings, self.index, forbidden, lambda _: None)[0]

        for label in ALL_LABELS:
            expected = self.analyze(replace(cfg, classes=(label,), cache_mode="off"))[0]
            np.testing.assert_array_equal(replay([label]), expected, err_msg=label)
        labels = ["tree", "building", "car", "animal"]
        union = np.logical_or.reduce([replay([label]) for label in labels])
        expected = finish_mask(union, replace(cfg, expand_pixels=3))[0]
        np.testing.assert_array_equal(replay(labels, 3), expected)
        np.testing.assert_array_equal(replay(cfg.selected_labels), initial[0])
        with self.assertRaises(MissingAnalysisError):
            self.analyze(replace(cfg, cache_mode="only", mask_threshold=0.4))

    def test_convert_full_without_source_and_reuse_verified_copy(self):
        from scene_mask.convert import run

        cfg = replace(self.config, cache_format="all", cache_mode="only")
        original = self.analyze()[0]
        data = self.source.read_bytes()
        self.source.unlink()
        self.assertEqual(run(self.index.root, cfg)["converted"], 1)
        self.assertEqual(run(self.index.root, cfg)["existing"], 1)
        self.assertEqual(self.index.stats().photos, 2)
        self.assertEqual(run(self.index.root, cfg, remove=True)["replaced"], 1)
        self.source.write_bytes(data)
        np.testing.assert_array_equal(self.analyze(cfg)[0], original)
        self.assertEqual(self.index.stats().photos, 1)

    def test_conversion_keeps_full_on_corruption_cancel_and_quota(self):
        from scene_mask.cache_index import all_key
        from scene_mask.convert import run

        self.analyze()
        key = cache_key(source_fingerprint(self.source, self.photo.size), self.config)
        self.assertTrue(run(self.index.root, self.config, True, lambda: True)["cancelled"])
        self.assertEqual(
            run(self.index.root, replace(self.config, cache_limit_gb=1e-10), True)["failed"], 1
        )
        self.assertEqual(run(self.index.root, self.config)["converted"], 1)
        (self.index.entry(all_key(key, self.config)) / "00000.smc").write_bytes(b"bad")
        self.assertEqual(run(self.index.root, self.config, True)["failed"], 1)
        self.assertTrue(self.index.entry(key).exists())

    def test_failed_refresh_restores_previous_archive(self):
        original = self.analyze()[0]
        real = Path.replace

        def fail(stage, target):
            if stage.parent.name == "staging" and not stage.name.endswith("-previous"):
                raise OSError("Injected promotion failure")
            return real(stage, target)

        with patch.object(Path, "replace", fail):
            result = self.analyze(replace(self.config, cache_mode="refresh"))
        self.assertFalse(result[3]["cache_saved"])
        np.testing.assert_array_equal(
            original, self.analyze(replace(self.config, cache_mode="only"))[0]
        )

    def test_compact_mismatch_is_not_counted_as_a_cache_hit(self):
        from scene_mask.runner import BatchRunner, RunSummary

        cfg = replace(self.config, cache_format="compact")
        self.analyze(cfg)
        other = self.root / "other.png"
        Image.new("RGB", self.photo.size, "red").save(other)
        first = self.photo
        self.photo = Photo(2, "other", str(other), first.size)
        changed = replace(cfg, classes=("house", "animal"))
        self.analyze(changed)
        runner = BatchRunner(
            self.root,
            self.root / "python",
            self.root,
            self.root,
            changed,
            analysis_cache=self.index.root,
        )
        self.assertEqual(
            runner.cache_first(
                [first, self.photo], RunSummary(2), lambda *_: None, lambda: False, lambda: None
            ),
            [self.photo, first],
        )
