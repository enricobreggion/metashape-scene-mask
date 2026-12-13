"""Main-thread Metashape operations, independent of Qt and inference libraries."""

from __future__ import annotations

from pathlib import Path

from .compat import enum_value, frame_token, supports_mask_frames
from .mask_operations import DIRECT_OPERATIONS, NATIVE_OPERATIONS, xor_grayscale
from .protocol import Photo, contained_file, png_size


def eligible_cameras(api, chunk):
    regular = enum_value(api.Camera, "Type", "Regular")
    return [
        camera
        for camera in chunk.cameras
        if camera.enabled and camera.photo and camera.type == regular
    ]


def source_path(camera, document_path: str) -> str:
    path = Path(camera.photo.path)
    if not path.is_absolute():
        if not document_path:
            raise ValueError("Save the project before processing relative photo paths")
        path = Path(document_path).parent / path
    return str(path.resolve())


class Selection:
    def __init__(self, api, selected_only: bool, require_sources: bool = True) -> None:
        self.api = api
        document = api.app.document
        chunk = document.chunk
        if chunk is None:
            raise ValueError("Open a project and select a chunk containing photos")
        if not callable(getattr(chunk, "generateMasks", None)):
            raise ValueError("This Metashape build does not provide generateMasks")
        self.fingerprint = (document.path, chunk.key, frame_token(chunk))
        self.supports_frames = supports_mask_frames(api)
        cameras = eligible_cameras(api, chunk)
        if selected_only:
            cameras = [camera for camera in cameras if camera.selected]
        if not cameras:
            raise ValueError("No enabled photos match the selection")
        self.cameras = {camera.key: camera for camera in cameras}
        self.photos = []
        for camera in cameras:
            source = source_path(camera, document.path)
            if require_sources and not Path(source).is_file():
                raise ValueError(f"Photo file not found: {camera.label}")
            # Do not call camera.photo.image(): that decodes entire rasters in
            # Metashape just to read two integers and can fill its native cache.
            if camera.sensor is None:
                raise ValueError(f"Camera has no sensor metadata: {camera.label}")
            self.photos.append(
                Photo(camera.key, camera.label, source, (camera.sensor.width, camera.sensor.height))
            )

    def _target(self, photo: Photo):
        document = self.api.app.document
        chunk = document.chunk
        if chunk is None or (document.path, chunk.key, frame_token(chunk)) != self.fingerprint:
            raise RuntimeError("The active project, chunk, or frame changed; import stopped")
        camera = self.cameras.get(photo.camera_key)
        if (
            camera is None
            or not camera.photo
            or source_path(camera, document.path) != photo.source
            or camera.sensor is None
            or (camera.sensor.width, camera.sensor.height) != photo.size
        ):
            raise RuntimeError(f"Camera or source photo changed: {photo.label}")
        return chunk, camera

    def import_mask(
        self,
        photo: Photo,
        mask: Path,
        receipt: dict,
        merge: bool = True,
        operation: str | None = None,
    ) -> None:
        chunk, camera = self._target(photo)
        operation = operation or ("union" if merge else "replace")
        if png_size(mask) != photo.size:
            raise ValueError(f"Mask dimensions do not match {photo.label}")
        if operation in {"subtract", "intersect"} and camera.mask is None:
            return  # The empty exclusion set remains empty.
        if receipt.get("source_stat") is not None:
            stat = Path(photo.source).stat()
            if [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns] != receipt["source_stat"]:
                raise RuntimeError("The source photo changed after segmentation")
        if operation != "xor" and operation not in NATIVE_OPERATIONS:
            raise ValueError("Unsupported mask operation")
        native_operation = enum_value(
            self.api, "MaskOperation", NATIVE_OPERATIONS.get(operation, "MaskOperationReplacement")
        )
        arguments = {
            "path": str(mask),
            "masking_mode": enum_value(self.api, "MaskingMode", "MaskingModeFile"),
            "mask_operation": native_operation,
            "cameras": [camera.key],
        }
        token_type, token = self.fingerprint[2]
        if self.supports_frames and token_type == "key":
            arguments["frames"] = [token]
        # Older APIs operate on the Chunk wrapper's current frame. They do not
        # accept frames=. Never call and retry after an unknown-keyword error.
        # A rollback copy exists for ONE photo only, never for the entire lot.
        previous = camera.mask.copy() if camera.mask is not None else None
        try:
            if operation == "xor":
                raw = contained_file(Path(receipt["raw_mask"]), mask.parent)
                count = photo.size[0] * photo.size[1]
                if raw.stat().st_size != count:
                    raise ValueError("XOR candidate dimensions do not match the photo")
                data = camera.mask.image().tostring() if camera.mask is not None else None
                with raw.open("rb") as stream:
                    output = xor_grayscale(data, stream, count)
                image = self.api.Image.fromstring(
                    output, photo.size[0], photo.size[1], channels="L"
                )
                result = self.api.Mask()
                result.setImage(image)
                camera.mask = result
            else:
                chunk.generateMasks(**arguments)
            if camera.mask is None:
                raise RuntimeError(f"Metashape did not import the mask for {photo.label}")
        except Exception:
            camera.mask = previous
            raise
        finally:
            del previous

    def direct_operation(self, photo: Photo, operation: str):
        if operation not in DIRECT_OPERATIONS:
            raise ValueError("This operation requires a category mask")
        _, camera = self._target(photo)
        previous = camera.mask.copy() if camera.mask is not None else None
        try:
            if operation == "clear":
                camera.mask = None
            elif camera.mask is not None:
                camera.mask = camera.mask.invert()
            else:
                image = self.api.Image.fromstring(
                    bytes(photo.size[0] * photo.size[1]), photo.size[0], photo.size[1], channels="L"
                )
                result = self.api.Mask()
                result.setImage(image)
                camera.mask = result
        except Exception:
            camera.mask = previous
            raise
        finally:
            del previous
