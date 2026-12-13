import io
import unittest

from scene_mask.mask_operations import xor_grayscale


class BooleanTests(unittest.TestCase):
    def test_xor_uses_excluded_pixel_semantics_and_bounded_blocks(self):
        a = bytes([0, 255, 255, 0, 255, 255])
        b = bytes([255, 0, 255, 0, 255, 255])
        self.assertEqual(
            xor_grayscale(a, io.BytesIO(b), 6, block_size=2), bytes([0, 0, 255, 255, 255, 255])
        )
        self.assertEqual(xor_grayscale(None, io.BytesIO(b), 6), b)

    def test_invalid_candidate_is_rejected(self):
        with self.assertRaises(ValueError):
            xor_grayscale(None, io.BytesIO(b"short"), 7)
