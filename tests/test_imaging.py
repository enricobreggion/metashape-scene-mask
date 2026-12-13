import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from scene_mask.config import Config
from scene_mask.imaging import (
    TRANSPOSE,
    expansion_radius,
    finish_mask,
    load_photo,
    save_mask,
    tile_starts,
    undo_orientation,
)


class ImagingTests(unittest.TestCase):
    def test_every_orientation_round_trips_at_original_resolution(self):
        source = np.arange(35, dtype=np.uint8).reshape(5, 7)
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation), Image.fromarray(source) as image:
                upright = (
                    image.transpose(TRANSPOSE[orientation]) if orientation in TRANSPOSE else image
                )
                restored = undo_orientation(upright, orientation)
                np.testing.assert_array_equal(restored, source)

    def test_tiles_cover_arbitrary_image_dimensions(self):
        for length in (1, 383, 768, 769, 8256, 10_001):
            for tile in (768, 1536):
                covered = np.zeros(length, bool)
                for start in tile_starts(length, tile, 0.25):
                    covered[start : start + tile] = True
                self.assertTrue(covered.all())

    def test_expansion_scales_and_preserves_every_original_pixel(self):
        config = Config()
        self.assertEqual(
            [expansion_radius((edge, edge // 2), config) for edge in (3000, 6000, 12000)],
            [4, 8, 16],
        )
        mask = np.zeros((31, 31), bool)
        mask[0, 0] = mask[15, 15] = True
        original = mask.copy()
        finished, radius = finish_mask(
            mask, replace(config, scale_expansion=False, expand_pixels=3)
        )
        self.assertEqual(radius, 3)
        self.assertTrue(finished[original].all())
        self.assertTrue(finished[12:19, 12:19].all())

    def test_source_is_unchanged_and_saved_mask_has_source_axes(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.png"
            target = Path(temporary) / "mask.png"
            with Image.new("RGB", (7, 5), (10, 90, 20)) as image:
                exif = Image.Exif()
                exif[274] = 8
                image.save(source, exif=exif)
            original = source.read_bytes()
            upright, orientation = load_photo(source, (7, 5), Config())
            self.assertEqual(upright.size, (5, 7))
            mask = np.zeros((7, 5), bool)
            mask[2, 1] = True
            save_mask(mask, orientation, (7, 5), target)
            with Image.open(target) as saved:
                self.assertEqual(saved.size, (7, 5))
                self.assertEqual(set(np.asarray(saved).ravel()), {0, 255})
            self.assertEqual(source.read_bytes(), original)
            upright.close()

    def test_oversized_photo_is_rejected_before_decode(self):
        with self.assertRaisesRegex(ValueError, "decode was not attempted"):
            load_photo(Path("does-not-exist.jpg"), (20_000, 20_000), Config())


if __name__ == "__main__":
    unittest.main()
