import json
import unittest
from pathlib import Path

from scene_mask.categories import CATEGORIES, selected_class_ids, selected_labels
from scene_mask.config import Config

LABELS = json.loads((Path(__file__).parent / "fixtures/ade20k_labels.json").read_text())


class CategoryTests(unittest.TestCase):
    def test_default_vegetation_ids_and_order_match_version_3(self):
        config = Config()
        self.assertEqual(config.categories, ("vegetation",))
        self.assertEqual(
            selected_class_ids(LABELS, config.categories, True, True), [4, 9, 17, 66, 72]
        )
        self.assertEqual(selected_class_ids(LABELS, config.categories, False, False), [4, 17, 72])

    def test_cars_people_and_poles_do_not_include_grass_or_buildings(self):
        labels = selected_labels(("cars", "people", "streetlights", "poles"), True, True)
        self.assertEqual(labels, {"car", "van", "person", "streetlight", "pole"})

    def test_buildings_are_optional_and_resolve_to_checkpoint_classes(self):
        self.assertNotIn("buildings", Config().categories)
        self.assertEqual(selected_class_ids(LABELS, ("buildings",), True, True), [1, 25, 48, 79])

    def test_all_groups_exist_in_the_pinned_checkpoint(self):
        categories = tuple(category.key for category in CATEGORIES)
        ids = selected_class_ids(LABELS, categories, True, True)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), len(selected_labels(categories, True, True)))

    def test_no_missing_class_is_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, "missing selected classes"):
            selected_class_ids({"0": "tree"}, ("people",), False, False)

    def test_empty_unknown_and_duplicate_categories_are_rejected(self):
        for values in (
            {"categories": []},
            {"categories": ["power_cables"]},
            {"categories": ["people", "people"]},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config.from_dict(values)

    def test_version_3_threshold_migrates_without_changing_the_input(self):
        values = {"vegetation_threshold": 0.41, "mask_grass": False}
        config = Config.from_dict(values)
        self.assertEqual(config.mask_threshold, 0.41)
        self.assertEqual(config.vegetation_threshold, 0.41)
        self.assertEqual(config.categories, ("vegetation",))
        self.assertIn("vegetation_threshold", values)
        self.assertNotIn("vegetation_threshold", config.to_dict())

    def test_conflicting_threshold_aliases_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            Config.from_dict({"vegetation_threshold": 0.4, "mask_threshold": 0.5})
