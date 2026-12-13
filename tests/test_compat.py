import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from test_metashape_api import fake_api

from scene_mask.compat import (
    check_host,
    dialog_exec,
    enum_value,
    frame_token,
    supports_mask_frames,
    version_tuple,
)
from scene_mask.metashape_api import Selection


class CompatibilityTests(unittest.TestCase):
    def test_version_suffixes_and_supported_minimum(self):
        for text, expected in (
            ("1.8.4 build 14856", (1, 8, 4)),
            ("2.3.2", (2, 3, 2)),
            ("2.0", (2, 0, 0)),
        ):
            self.assertEqual(version_tuple(text), expected)
            api = SimpleNamespace(
                app=SimpleNamespace(
                    version=text, addMenuItem=lambda *_: None, removeMenuItem=lambda *_: None
                )
            )
            check_host(api)
        with self.assertRaises(RuntimeError):
            check_host(SimpleNamespace(app=SimpleNamespace(version="1.7.6")))

    def test_qt_scoped_and_legacy_enum_aliases(self):
        modern = SimpleNamespace(StandardButton=SimpleNamespace(Ok=1))
        legacy = SimpleNamespace(Ok=1)
        self.assertEqual(enum_value(modern, "StandardButton", "Ok"), 1)
        self.assertEqual(enum_value(legacy, "StandardButton", "Ok"), 1)
        self.assertEqual(dialog_exec(SimpleNamespace(exec=lambda: 7)), 7)
        self.assertEqual(dialog_exec(SimpleNamespace(exec_=lambda: 7)), 7)

    def test_integer_and_object_frame_identities(self):
        self.assertEqual(frame_token(SimpleNamespace(frame=2)), ("index", 2))
        self.assertEqual(frame_token(SimpleNamespace(frame=SimpleNamespace(key=21))), ("key", 21))

    def test_task_capability_takes_priority_over_version_guess(self):
        api = SimpleNamespace(
            app=SimpleNamespace(version="2.3.2"),
            Tasks=SimpleNamespace(GenerateMasks=lambda: object()),
        )
        self.assertFalse(supports_mask_frames(api))

    def test_old_apis_are_never_called_with_frames_keyword(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.png"
            mask = Path(temporary) / "mask.png"
            with Image.new("RGB", (3, 2)) as photo:
                photo.save(source)
            with Image.new("L", (3, 2), 255) as raster:
                raster.save(mask)
            for version in ("1.8.4", "2.0.4", "2.1.4", "2.2.0", "2.3.2"):
                with self.subTest(version=version):
                    api = fake_api(source)
                    api.app.version = version
                    chunk = api.app.document.chunk
                    modern = version_tuple(version) >= (2, 2, 0)
                    chunk.frame = SimpleNamespace(key=17) if modern else 0
                    original = chunk.generateMasks
                    calls = []

                    def generate(**options):
                        self.assertEqual("frames" in options, modern)
                        calls.append(options)
                        original(**options)

                    chunk.generateMasks = generate
                    selection = Selection(api, selected_only=True)
                    selection.import_mask(selection.photos[0], mask, {}, True)
                    self.assertEqual(len(calls), 1)
                    if modern:
                        self.assertEqual(calls[0]["frames"], [17])

    def test_legacy_flat_metashape_constants(self):
        api = SimpleNamespace(MaskOperationUnion="union")
        self.assertEqual(enum_value(api, "MaskOperation", "MaskOperationUnion"), "union")
