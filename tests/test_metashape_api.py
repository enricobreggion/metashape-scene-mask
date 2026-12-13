"""Check import transaction boundaries without a Metashape license."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from scene_mask.metashape_api import Selection


class FakeMask:
    active_copies = 0
    peak_copies = 0

    def __init__(self, value="original", backup=False):
        self.value, self.backup = value, backup
        if backup:
            FakeMask.active_copies += 1
            FakeMask.peak_copies = max(FakeMask.peak_copies, FakeMask.active_copies)

    def copy(self):
        return FakeMask(self.value, backup=True)

    def __del__(self):
        if self.backup:
            FakeMask.active_copies -= 1


def fake_api(source, count=3, fail_key=None):
    def never_decode():
        raise AssertionError("Metashape raster decode must not be used for preflight")

    cameras = [
        SimpleNamespace(
            key=index,
            label=str(index),
            enabled=True,
            selected=index == 1,
            type="regular",
            photo=SimpleNamespace(path=str(source), image=never_decode),
            sensor=SimpleNamespace(width=3, height=2),
            mask=FakeMask(),
        )
        for index in range(count)
    ]

    def generate(**options):
        camera = cameras[options["cameras"][0]]
        camera.mask = FakeMask("imported")
        if camera.key == fail_key:
            raise RuntimeError("Injected native import error")

    chunk = SimpleNamespace(
        cameras=cameras, key=5, frame=SimpleNamespace(key=7), generateMasks=generate
    )
    document = SimpleNamespace(path="project.psx", chunk=chunk)
    return SimpleNamespace(
        app=SimpleNamespace(document=document),
        Camera=SimpleNamespace(Type=SimpleNamespace(Regular="regular")),
        MaskOperation=SimpleNamespace(
            MaskOperationUnion="union", MaskOperationReplacement="replace"
        ),
        MaskingMode=SimpleNamespace(MaskingModeFile="file"),
    )


class MetashapeAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.source = Path(self.temporary.name) / "source.png"
        self.mask = Path(self.temporary.name) / "mask.png"
        with Image.new("RGB", (3, 2)) as photo:
            photo.save(self.source)
        with Image.new("L", (3, 2), 255) as mask:
            mask.save(self.mask)
        FakeMask.peak_copies = 0

    def tearDown(self):
        self.temporary.cleanup()

    def test_preflight_does_not_decode_and_import_holds_only_one_rollback_copy(self):
        api = fake_api(self.source, count=500)
        selection = Selection(api, selected_only=False)
        for photo in selection.photos:
            selection.import_mask(photo, self.mask, {}, merge=True)
        self.assertEqual(FakeMask.peak_copies, 1)
        self.assertEqual(FakeMask.active_copies, 0)
        self.assertTrue(
            all(camera.mask.value == "imported" for camera in api.app.document.chunk.cameras)
        )

    def test_selected_photos_only(self):
        selection = Selection(fake_api(self.source), selected_only=True)
        self.assertEqual([photo.camera_key for photo in selection.photos], [1])

    def test_failed_import_rolls_back_only_current_photo(self):
        api = fake_api(self.source, fail_key=1)
        selection = Selection(api, selected_only=False)
        selection.import_mask(selection.photos[0], self.mask, {}, merge=False)
        with self.assertRaises(RuntimeError):
            selection.import_mask(selection.photos[1], self.mask, {}, merge=False)
        self.assertEqual(
            [camera.mask.value for camera in api.app.document.chunk.cameras],
            ["imported", "original", "original"],
        )

    def test_project_change_stops_import(self):
        api = fake_api(self.source)
        selection = Selection(api, selected_only=False)
        api.app.document.path = "another.psx"
        with self.assertRaisesRegex(RuntimeError, "project"):
            selection.import_mask(selection.photos[0], self.mask, {}, merge=True)
