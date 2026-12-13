"""Native mask boolean semantics in a new temporary Metashape document."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import Metashape
    from PIL import Image

    from scene_mask.metashape_api import Selection

    with tempfile.TemporaryDirectory(prefix="scene-mask-native-ops-") as temporary:
        folder = Path(temporary)
        source, candidate = folder / "photo.png", folder / "candidate.png"
        Image.new("RGB", (3, 2)).save(source)
        a, b = bytes([0, 255, 255, 0, 255, 255]), bytes([255, 0, 255, 0, 255, 255])
        Image.frombytes("L", (3, 2), b).save(candidate)
        raw = folder / "candidate.raw"
        raw.write_bytes(b)
        document = Metashape.Document()
        chunk = document.addChunk()
        chunk.addPhotos([str(source)])
        api = SimpleNamespace(
            app=SimpleNamespace(document=document, version=Metashape.app.version),
            Camera=Metashape.Camera,
            MaskOperation=Metashape.MaskOperation,
            MaskingMode=Metashape.MaskingMode,
            Tasks=Metashape.Tasks,
            Image=Metashape.Image,
            Mask=Metashape.Mask,
        )
        selection = Selection(api, False)
        camera, photo = chunk.cameras[0], selection.photos[0]

        def set_mask(data):
            camera.mask = None
            if data is not None:
                mask = Metashape.Mask()
                mask.setImage(Metashape.Image.fromstring(data, 3, 2, channels="L"))
                camera.mask = mask

        for initial in (a, None):
            previous = initial if initial is not None else bytes([255] * 6)
            expected = {
                "union": bytes(x & y for x, y in zip(previous, b)),
                "replace": b,
                "subtract": bytes(x | (255 ^ y) for x, y in zip(previous, b)),
                "intersect": bytes(x | y for x, y in zip(previous, b)),
                "xor": bytes(255 ^ x ^ y for x, y in zip(previous, b)),
            }
            for operation, wanted in expected.items():
                set_mask(initial)
                selection.import_mask(photo, candidate, {"raw_mask": str(raw)}, operation=operation)
                actual = (
                    camera.mask.image().tostring() if camera.mask is not None else bytes([255] * 6)
                )
                assert actual == wanted, (operation, initial, actual, wanted)
            set_mask(initial)
            selection.direct_operation(photo, "invert")
            assert camera.mask.image().tostring() == bytes(255 ^ x for x in previous)
            selection.direct_operation(photo, "clear")
            assert camera.mask is None
        assert source.is_file()
    print(
        "Native Metashape: union, replace, subtract, intersect, XOR, invert and clear, with/without existing masks: OK"
    )


if __name__ == "__main__":
    main()
