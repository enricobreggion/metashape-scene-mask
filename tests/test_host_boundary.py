"""Keep the host-side package compatible with the embedded Python runtime."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class HostBoundaryTests(unittest.TestCase):
    def test_host_modules_parse_on_python_38_and_have_no_inference_imports(self):
        files = [ROOT / "metashape_scene_mask.py"] + [
            ROOT / "scene_mask" / name
            for name in (
                "__init__.py",
                "categories.py",
                "compat.py",
                "config.py",
                "protocol.py",
                "paths.py",
                "errors.py",
                "runner.py",
                "metashape_api.py",
                "metashape_ui.py",
                "cache_index.py",
                "mask_operations.py",
                "qt_widgets.py",
            )
        ]
        forbidden = {"torch", "transformers", "numpy", "scipy", "PIL"}
        for path in files:
            with self.subTest(path=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 8))
                imported = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imported.update(alias.name.split(".")[0] for alias in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        imported.add(node.module.split(".")[0])
                self.assertFalse(imported & forbidden)
