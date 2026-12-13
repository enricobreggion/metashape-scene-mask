# Architecture

## Process boundaries

```mermaid
flowchart LR
    M[Metashape main thread] --> S[Batch supervisor]
    S --> W[Disposable external worker]
    W --> P[Atomic PNG and receipt]
    P --> I[Validate and import one mask]
    I --> A[Acknowledge commit and delete PNG]
    A --> W
```

- `metashape_scene_mask.py`: source-folder launcher and module isolation.
- `metashape_ui.py`, `qt_widgets.py`: modeless panel, hierarchy, cache controls, progress and busy guard.
- `metashape_api.py`: selection metadata, context guards, and per-camera import rollback.
- `categories.py`: explicit user groups and checkpoint-label selection; no second model.
- `compat.py`: host versions, old/new frame identities, API capabilities, Qt enums and dialog execution.
- `runner.py`: process lifetime, watchdog, acknowledgement, and bounded retries.
- `worker.py`: lazy model lifetime, per-photo processing, and atomic receipts.
- `analysis.py`: cache lookup, streaming replay, inference on misses, and source guards.
- `analysis_cache.py`, `cache_index.py`: lossless view archive, locks, quotas and LRU.
- `predictions.py`: full-class query data, view geometry and shared FP32 CPU score reduction.
- `mask_operations.py`: exclusion-set operations and bounded-chunk XOR without NumPy in the GUI.
- `segmentation.py`: single-owner Mask2Former inference and bounded tile preparation.
- `imaging.py`: source orientation, tile geometry, expansion, and PNG output.
- `config.py`, `protocol.py`, `paths.py`, `errors.py`: small shared contracts.

PyTorch, NumPy, Pillow, and SciPy are never imported into the Metashape GUI process.
Every Metashape API operation is executed by the application's main thread.

## Commit and recovery rules

The supervisor creates an attempt directory containing a manifest for at most
`worker_photo_limit` photos. The worker loads one photo and creates its mask in a
temporary `.part` file. After replacement with the final PNG, it frees the photo
buffers and atomically writes a receipt.

The parent validates protocol, attempt ID, selected camera, source path, raster
dimensions, grayscale PNG header, and containment inside the temporary directory.
It also verifies that the receipt identifies the requested class selection; it rechecks the source stat signature before applying a result.
It imports that mask, deletes the PNG, and sends the camera key through the child's
stdin. The child waits for that acknowledgement before opening another photo.
Closing the parent pipe prevents an orphaned child from continuing the remaining lot.

The committed-camera set is independent of receipt files. A crash between import and
acknowledgement never schedules that photo again. A new process handles one CPU retry;
it does not attempt to repair a poisoned GPU context in place. Unstarted photos do
not consume retries. A permanent failure is reported without discarding earlier imports.

Cancellation or an import callback error always terminates and reaps the current child.
No queued model calls survive the run. The temporary job tree is owned by a context
manager in the UI and is removed after the supervised children have closed their files.

## Memory management

The old UI decoded each original raster just to obtain its size and later copied all
existing masks before any import. Scene Mask reads dimensions from sensor metadata and
keeps at most one import rollback copy. This addresses concrete sources of native RAM
pressure; it is not proof of the cause of every previously observed native crash.

The worker no longer contains CLIPSeg, full-resolution detail-guidance arrays, branch
recovery, shared-model concurrent CPU inference, or full-image prefetch. Its lifetime
is bounded by a small number of photos even if an accelerator allocator retains memory.

## Full analysis boundary

The worker hashes encoded source bytes in bounded blocks and reads the image header before
looking up an entry. Raw class probabilities and sigmoid query masks are copied to FP32 CPU
arrays after each forward call. Live analysis and replay use the same normalized score
reduction and resizing, followed by thresholds, gap closing and scaled expansion.

Each view is a byte-shuffled, zlib-compressed little-endian FP32 record with bounded shapes,
lengths and a SHA-256 checksum. There is no pickle or lossy quantization. One complete photo
is the unit of reuse. Staging plus an atomic directory move protects visibility; kernel
locks pin readers/writers, and a global lock serializes quota reservations and promotion.
Active data is never intentionally evicted. Failed writes are cleaned up and masking continues.

Replay imports image/numerical libraries in its worker but never initializes Torch or
Transformers. Changing selected classes, thresholds or finishing settings does not change
the neural view plan. The cache key therefore excludes those mask choices. The source
fingerprint and pinned model/processor/view contract prevent reuse of incompatible analysis.

Native union, replacement, difference and intersection operate on excluded pixels. XOR
uses a temporary grayscale byte stream with 1 MiB chunks and stdlib integer operations.
Clear and invert bypass the worker. Temporary PNG/raw masks are deleted after the import
callback, and the job directory is removed at run end. No persistent RGB copies are created.


## Bounded parallel work

One worker owns the model. During GPU inference up to four CPU threads score and
compress prior views. Replay parallelizes verification, inflation and scoring, then
merges views in order. Only a bounded number of views is queued. Low memory mode
or disabled preparation uses serial view processing. CPU inference retains native
Torch threading. Before a mixed batch the supervisor checks content fingerprints
in a background thread and schedules existing entries before any new writes.

Compact entries use a separate key derived from the full key and score thresholds.
The worker scores presets independently using the live reducer, packs rows into bits
and merges overlapping tiles before lossless compression. Replay validates the selected
payload and restores the binary mask before applying the current finishing settings.
