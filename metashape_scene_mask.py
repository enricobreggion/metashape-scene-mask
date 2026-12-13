"""Load this file with Tools > Run Script in Metashape Professional."""

import hashlib
import importlib.util
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    # Isolate each extracted copy and reload its UI when Run Script is used.
    # Otherwise Python can silently reuse modules from a different release.
    namespace = "_metashape_scene_mask_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    for name in list(sys.modules):
        if name == namespace or name.startswith(namespace + "."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        namespace,
        root / "scene_mask" / "__init__.py",
        submodule_search_locations=[str(root / "scene_mask")],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[namespace] = package
    spec.loader.exec_module(package)
    ui = __import__(namespace + ".metashape_ui", fromlist=["register"])
    ui.register(root)


if __name__ == "__main__":
    main()
