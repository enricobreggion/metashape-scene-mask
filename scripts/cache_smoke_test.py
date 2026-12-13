"""Real-model cache replay in fresh workers; uses only a generated photo."""

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Existing model weight cache")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--all-classes", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from PIL import Image, ImageDraw

    from scene_mask.cache_index import CacheIndex
    from scene_mask.config import Config
    from scene_mask.protocol import Photo
    from scene_mask.runner import BatchRunner

    with tempfile.TemporaryDirectory(prefix="scene-mask-cache-smoke-") as temporary:
        folder = Path(temporary)
        source = folder / "generated.png"
        with Image.new("RGB", (256, 128), (185, 190, 195)) as image:
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 100, 256, 128), fill=(40, 100, 35))
            draw.ellipse((140, 10, 240, 115), fill=(35, 90, 30))
            draw.rectangle((30, 30, 100, 110), fill=(175, 125, 90))
            image.save(source)
        original = source.read_bytes()
        photo = Photo(1, source.name, str(source), (256, 128))
        config = replace(
            Config(),
            offline=True,
            cache_format="all" if args.all_classes else "compact" if args.compact else "full",
            device=args.device,
            classes=("tree", "plant", "palm", "grass", "flower", "car", "person"),
            categories=(),
        )
        outputs, receipts, summaries = [], [], []
        for step, settings in enumerate(
            (
                config,
                replace(config, cache_mode="only", operation="xor"),
                replace(
                    config,
                    cache_mode="only",
                    classes=("car",) if args.compact else ("building", "wall", "windowpane"),
                    mask_threshold=config.mask_threshold
                    if args.compact or args.all_classes
                    else 0.25,
                    expand_pixels=12,
                ),
            )
        ):

            def commit(photo, mask, receipt):
                outputs.append(mask.read_bytes())
                receipts.append(receipt)
                if settings.operation == "xor":
                    assert Path(receipt["raw_mask"]).stat().st_size == 256 * 128

            jobs = folder / f"jobs-{step}"
            runner = BatchRunner(
                root,
                Path(sys.executable),
                args.cache,
                jobs,
                settings,
                analysis_cache=folder / "analysis",
            )
            summary = runner.run([photo], commit, lambda *_: None, lambda: False)
            assert not summary.fatal_error and not summary.failures, asdict(summary)
            assert len(summary.imported_keys) == 1
            assert not list(jobs.glob("*/mask-*"))
            summaries.append(asdict(summary))
        assert outputs[0] == outputs[1], "Replay must preserve the initial mask exactly"
        assert receipts[0]["cache_saved"] and receipts[0]["device"] == args.device
        assert all(
            r["cache_hit"] and r["model_calls"] == 0 and not r["torch_loaded"] for r in receipts[1:]
        )
        assert source.read_bytes() == original
        print(
            json.dumps(
                {
                    "device": args.device,
                    "initial_model_calls": receipts[0]["model_calls"],
                    "saved_bytes": CacheIndex(folder / "analysis").stats().bytes,
                    "replay_model_calls": [r["model_calls"] for r in receipts[1:]],
                    "replay_torch_loaded": [r["torch_loaded"] for r in receipts[1:]],
                    "identical_replay": True,
                    "changed_classes": list(receipts[2]["classes"]),
                    "temporary_masks_remaining": 0,
                }
            )
        )


if __name__ == "__main__":
    main()
