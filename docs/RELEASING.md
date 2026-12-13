# Release checklist

1. Update the version in `scene_mask/__init__.py`, `pyproject.toml`, and `CITATION.cff`.
2. Review dependencies, third-party notices, the changelog and screenshots.
3. Record platform tests and remaining gaps in [Testing](TESTING.md).
4. Build from a clean checkout. Inspect the file list and verify the manifest.
5. Check CI, tag the tested commit as `vX.Y.Z`, then attach the ZIP and its SHA-256 checksum
   to the corresponding GitHub release. Test a fresh installation from that download.

## Build the source distribution

```sh
python -m unittest discover -s tests -v
python -m ruff check .
python -m ruff format --check .
python scripts/package_release.py
```

The output is `dist/metashape-scene-mask-<version>.zip`. It contains the root
launcher, setup scripts, portable configuration, Python modules, docs, tests, and CI
configuration. `MANIFEST.sha256` records the contents. The same source bytes produce
the same ZIP bytes with the same build toolchain; file timestamps and text line endings
are normalized.

The packager uses an allowlist rather than recursively archiving a working tree.
`config.local.json`, `.venv`, caches, weights, logs, user images, project files, and all
files outside the declared source trees are excluded.

The supplied CI workflow runs unit/regression tests and Ruff on Windows, Linux,
and macOS with Python 3.10 and 3.13. It does not install Metashape, download model
weights, or claim a native GUI/GPU test. It contains no publishing job or credentials.
