# Contributing

Keep the Metashape UI independent of the inference environment. Do not import neural
libraries into `metashape_ui.py`, `metashape_api.py`, or the source launcher.
Metashape calls belong on its main thread; a worker owns its model exclusively.

## Local checks

```sh
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python -m ruff check .
python -m ruff format --check .
```

Tests use generated images, fake host objects, and actual fault-injection child
processes. They must not depend on private photos, a developer's home directory,
model downloads, a Metashape license, or access to a GPU.

Changes to recovery must cover the number of retries, already committed cameras,
child reaping, cancellation, and temporary-file lifetime. Changes to tiling or
orientation must preserve source raster coordinates and coverage.

The optional `scripts/smoke_test.py` exercises the real model. `--native` additionally
requires the separately installed Metashape Python API. This creates only a temporary
project and generated photos, never uses an open GUI project, and is not part of CI.

For a bug report, include versions, hardware/device, photo count and dimensions,
memory mode, whether Metashape or only a worker stopped, and a redacted log excerpt.
Do not upload client imagery, project files, local paths, or access tokens by default.
