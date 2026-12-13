import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "package_release", ROOT / "scripts/package_release.py"
)
PACKAGER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGER)


class DistributionTests(unittest.TestCase):
    def test_runtime_json_nested_under_source_trees_is_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in PACKAGER.ROOT_FILES:
                (root / name).write_text("source")
            for name in PACKAGER.SOURCE_TREES:
                (root / name).mkdir()
            runtime = root / "scene_mask/analysis-cache/entries" / ("a" * 64)
            runtime.mkdir(parents=True)
            (runtime / "manifest.json").write_text("private")
            (root / "scene_mask/preferences.json").write_text("private")
            (root / "scene_mask/labels.json").write_text("public")
            names = {path.relative_to(root).as_posix() for path in PACKAGER.source_files(root)}
            self.assertIn("scene_mask/labels.json", names)
            self.assertFalse(
                any("analysis-cache" in name or "preferences.json" in name for name in names)
            )

    def test_release_is_reproducible_complete_and_excludes_private_runtime_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = PACKAGER.build(ROOT, Path(temporary) / "first.zip")
            second = PACKAGER.build(ROOT, Path(temporary) / "second.zip")
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with ZipFile(first) as archive:
                names = archive.namelist()
                for asset in PACKAGER.DOC_ASSETS:
                    self.assertEqual(
                        archive.read("metashape-scene-mask/" + asset), (ROOT / asset).read_bytes()
                    )
                self.assertTrue(any(name.endswith("metashape_scene_mask.py") for name in names))
                self.assertFalse(
                    any(
                        "config.local.json" in name
                        or "/.venv/" in name
                        or "__pycache__" in name
                        or "model_cache" in name
                        or name.endswith((".log", ".safetensors", ".jpg"))
                        or (
                            name.endswith(".png")
                            and name.split("/", 1)[1] not in PACKAGER.DOC_ASSETS
                        )
                        for name in names
                    )
                )
                manifest = archive.read("metashape-scene-mask/MANIFEST.sha256").decode()
                for line in manifest.splitlines():
                    checksum, name = line.split("  ", 1)
                    self.assertEqual(
                        hashlib.sha256(archive.read("metashape-scene-mask/" + name)).hexdigest(),
                        checksum,
                    )
                shell = archive.getinfo("metashape-scene-mask/setup_linux.sh")
                self.assertEqual((shell.external_attr >> 16) & 0o777, 0o755)
