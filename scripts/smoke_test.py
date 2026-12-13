"""Optional real-model smoke test using only generated photos and an isolated project."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "auto", "cuda", "mps"))
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["vegetation"],
        help="Category IDs to exercise with the same model",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Also exercise the separately installed Metashape Python API",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from dataclasses import replace

    import numpy as np
    from PIL import Image, ImageDraw

    from scene_mask.config import Config
    from scene_mask.metashape_api import Selection
    from scene_mask.protocol import Photo
    from scene_mask.runner import BatchRunner

    with tempfile.TemporaryDirectory(prefix="scene-mask-smoke-") as temporary:
        directory = Path(temporary)
        sources = []
        for index in range(2):
            path = directory / f"generated-{index}.png"
            with Image.new("RGB", (256, 128), (185, 190, 195)) as raster:
                draw = ImageDraw.Draw(raster)
                draw.rectangle((0, 100, 256, 128), fill=(40, 100, 35))
                draw.ellipse((140, 10, 240, 115), fill=(35, 90, 30))
                draw.rectangle((30, 30, 100, 110), fill=(175, 125, 90))
                raster.save(path)
            sources.append(path)
        originals = [path.read_bytes() for path in sources]
        selection = None
        if args.native:
            import Metashape

            document = Metashape.Document()
            chunk = document.addChunk()
            chunk.addPhotos([str(path) for path in sources])
            api = SimpleNamespace(
                app=SimpleNamespace(document=document, version=Metashape.app.version),
                Camera=Metashape.Camera,
                MaskOperation=Metashape.MaskOperation,
                MaskingMode=Metashape.MaskingMode,
                Tasks=Metashape.Tasks,
            )
            selection = Selection(api, selected_only=False)
            photos = selection.photos
        else:
            photos = [
                Photo(index, path.name, str(path), (256, 128)) for index, path in enumerate(sources)
            ]
        devices = []
        effective_batches = []
        model_calls = []

        def commit(photo, mask, receipt):
            assert receipt["categories"] == args.categories
            with Image.open(mask) as raster:
                assert raster.size == photo.size
                assert set(np.unique(np.asarray(raster))) <= {0, 255}
            if selection:
                selection.import_mask(photo, mask, receipt, merge=False)
            devices.append(receipt["device"])
            effective_batches.append(receipt["batch_size"])
            model_calls.append(receipt["model_calls"])

        config = replace(
            Config(),
            categories=tuple(args.categories),
            offline=True,
            device=args.device,
            worker_photo_limit=1,
            cache_mode="off",
        )
        runner = BatchRunner(
            root,
            Path(sys.executable),
            args.cache,
            directory / "jobs",
            config,
            analysis_cache=directory / "analysis-cache",
        )
        summary = runner.run(photos, commit, lambda *_: None, lambda: False)
        assert not summary.fatal_error, summary.fatal_error
        assert not summary.failures, summary.failures
        assert len(summary.imported_keys) == 2
        assert not list((directory / "jobs").glob("*/mask-*.png"))
        assert [path.read_bytes() for path in sources] == originals
        if args.device in {"mps", "cuda"}:
            assert all(device == args.device for device in devices), devices
        if selection:
            assert all(camera.mask is not None for camera in chunk.cameras)
        print(
            json.dumps(
                {
                    "photos": 2,
                    "devices": devices,
                    "categories": args.categories,
                    "native_api": args.native,
                    "effective_batches": effective_batches,
                    "model_calls": model_calls,
                    "worker_starts": summary.worker_starts,
                    "temporary_masks_remaining": 0,
                }
            )
        )


if __name__ == "__main__":
    main()
