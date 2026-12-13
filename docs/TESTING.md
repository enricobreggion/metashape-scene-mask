# Validation record

Recorded on **13 December 2026** during **1.0.0** development, including the final release candidate.
These local results are separate from [GitHub Actions](https://github.com/enricobreggion/metashape-scene-mask/actions).

## Automated regression checks

All **76 tests passed** locally. The suite includes real supervised child processes,
synthetic model predictions and Metashape API doubles. It covers:

- 97 photos over 25 recycled workers, streaming receipts and immediate mask cleanup.
- Abrupt worker exit, fresh CPU retry, bounded repeat failures and continuation.
- Cancellation, timeout, fatal initialization and import-callback failure.
- Source/camera/context guards, path containment, dimensions and class-selection receipts.
- Windows-style atomic-write conflicts and preservation of venv executable paths.
- Metadata-only preflight and 500 simulated imports with one rollback copy at a time.
- Original image/tile handling, all EXIF orientations, expansion and batch OOM recovery.
- All 150 classes covered once in the hierarchy and legacy vegetation/group compatibility.
- Lossless FP32 archive round trip and identical live/replay masks with synthetic predictions.
- Different replay classes, thresholds and expansion; all eight EXIF orientations in replay.
- Disabled saving, cache-only misses, corrupt manifests/views and oversized decode headers.
- LRU eviction with pinned entries, automatic/custom quota calculation and storage failure.
- Complete orphan recovery, incomplete staging cleanup and clear preserving unknown folders.
- Exclusion-set XOR and invalid/truncated candidate data.
- Python 3.8 grammar and absence of neural/image imports in all GUI-side modules.
- Reproducible packaging, manifest hashes and exclusion of nested runtime JSON/cache data.

The current Qt6 dialog also passed a separate offscreen check: all class leaves, parent
selection and partial states, vegetation preset, empty-selection guard, save checkbox,
automatic/custom GiB controls, cache-only mode, operation state, repeated Apply, busy-close
guard, refreshed selected-photo count, and actual Clear application/report generation.
This check used an isolated host double and temporary preferences, not the user's GUI.

These are behavior tests, not a native memory benchmark of large real-photo batches.

## Real model and native API

Environment: macOS ARM64, Python 3.13.9, PyTorch 2.15.0, Transformers 4.57.1,
Metashape Python API 2.3.2. Only generated photos and temporary documents were used.

| Check | Result |
|---|---|
| CPU: first analysis and saved all-class query archive, generated 256 × 128 photo | Passed; 4 model calls |
| Apple MPS: same workflow with explicit GPU selection | Passed; 3 model calls, batch 2 |
| Fresh worker replay of the initial selection on CPU and MPS archives | Byte-identical final PNG; 0 model calls; Torch not loaded |
| Another fresh replay choosing building/wall/window classes and different threshold/expansion | Passed; 0 model calls; Torch not loaded |
| Archive and temporary file behavior | About 11 MiB for this small example; no source changes or temporary PNG/raw leftovers |
| Native union, replace, subtract, intersect, XOR, invert and clear | Passed with existing masks and with no initial mask |

The native operation test compares exact bytes against exclusion-set truth tables using
a new 3 × 2 photo/document. The model tests validate inference, lossless replay and worker
boundaries. They do not measure category accuracy or performance on real photographs.
Replay still
hashes source bytes, decompresses predictions and composes native-size masks on CPU.

## Local timing sample

On Apple MPS, a generated 5280 × 3956 image with 147 views took 30.85 seconds before
and 19.13 seconds after overlapping compression and scoring with inference. Both runs
used 74 forward calls and produced identical PNG bytes. For a separate cached 147-view
image, reading and scoring fell from 1.46 to 0.40 seconds. Finishing took another
0.31 seconds in each case. The output mask hashes matched. These are single samples,
excluding host import and batch preflight. Actual time varies by hardware and image.

Reproduce the new checks in the appropriate installed environment:

```sh
python -m unittest discover -s tests -v
QT_QPA_PLATFORM=offscreen python tests/qt_smoke.py
python scripts/cache_smoke_test.py --cache /path/to/existing/model/cache --device cpu
python scripts/cache_smoke_test.py --cache /path/to/existing/model/cache --device mps
python scripts/native_operations_smoke.py
```

Qt checks require PySide6. Native operation checks require the separately installed
Metashape Python API. Model checks run offline and require the pinned checkpoint to be
cached. Explicit accelerator tests fail rather than accept CPU fallback. On Windows,
set the Qt environment variable using the shell's appropriate syntax.

## Not yet validated

- Physical Windows, Linux or NVIDIA CUDA; Windows cache locking and quota contention.
- Actual Metashape 1.8/early-2.x hosts; their keyword/frame layouts are tested with doubles.
- Every native GUI version; current Qt6 was tested offscreen.
- Long production batches with many full-resolution real photos and substantial existing masks.
- Multiple concurrent real model workers, external/network cache drives and crash injection
  at every filesystem commit boundary.
- Quantitative category accuracy against annotated real photographs, or native RAM/GPU
  benchmarks comparing cache/restart settings.

The CI matrix covers the source/protocol layer on three operating systems.
CI does not replace native host and hardware checks.

## Compact storage sample

Three existing 5280 × 3956 full archives were read into temporary compact caches.
Full entries were about 458 MB each. Compact files occupied 229376, 356352 and
323584 bytes on disk, excluding directory and lock overhead. Vegetation, Buildings
& parts, their combined selection, Vehicles and Car matched full replay pixel for
pixel on each image. These three samples do not predict every scene. A separate
CPU smoke test with `--compact` verified identical replay and a switch to Car in
fresh workers without loading Torch. No 1000-photo production run was performed.

## All 150 storage and replay

Three 5280 × 3956 archives yielded 602112, 942080 and 917504 bytes of allocated
file space in temporary All 150 entries, excluding directory and lock overhead.
Five exact selections matched full replay per photo. A synthetic regression checks
all 150 individual masks, an unseen union, expansion and threshold invalidation.
The CPU smoke test with `--all-classes` replayed the initial selection and an unseen
building, wall and windowpane combination in fresh workers without loading Torch.

Offline conversion was tested on 16 Full entries. Tests cover missing sources, existing destinations, quota exhaustion, cancellation, corrupt copies, optional removal and the Qt button.


## Release candidate 5 review

The regression suite includes a failed GPU initialization followed by a crashing CPU
worker, failed archive replacement with restoration of the previous data, and Compact
selection checks during batch ordering. The three-tab dialog was rendered offscreen.
The GUI test exercised conversion and repeated application. Native API operations
passed on generated masks. CPU Full and Apple MPS All 150 smoke runs confirmed
identical first-selection replay and changed selections without loading Torch.
