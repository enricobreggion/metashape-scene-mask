# Compatibility

The UI and the AI worker use different interpreters. An older embedded Metashape Python
does not need to load modern PyTorch or match the worker's Python version.

## Host application

| Component | Target / handling | Evidence |
|---|---|---|
| Metashape Professional 1.8.x | `generateMasks` without `frames=`; integer active-frame identity | API 1.8.4 documentation and regression doubles |
| Professional 2.0.x–2.1.x | Same legacy keyword set | API 2.0.4 documentation and regression doubles |
| Professional 2.2.x–2.x | Frame-list support detected from `Tasks.GenerateMasks`; explicit key when available | API change log and regression doubles; native API 2.3.2 smoke test |
| Embedded Python | 3.8 or newer | Host sources parsed using the 3.8 grammar; real run on 3.13 external API |
| PySide2 / Qt5 | Legacy or scoped enum names; `exec_` or `exec` | Compatibility-unit tests; native GUI not exhaustively tested |
| PySide6 / Qt6 | Scoped enums and `exec` | Actual headless Qt6 options-dialog smoke test |

The adapter checks capabilities before the first import. It does not retry an already
mutating `generateMasks` call with different keywords after catching a TypeError. Older
per-frame Chunk wrappers operate on their current frame as documented; frame identity
is checked again before each import. Menu entries, masks, and original photos are not
used to probe compatibility destructively.

1.8 is the declared minimum. Metashape Standard and older PhotoScan installations are
not supported. A future host build must still expose the required API; accepting its
version number is not a promise of physical validation.

## Operating systems and worker

| Environment | Preparation | Physical validation in this revision |
|---|---|---|
| Windows x64, CPU | Batch installer, Python launcher fallback, `Scripts/python.exe`, argument lists without shell quoting | Not run on a Windows machine |
| Windows / Linux, NVIDIA CUDA | Official PyTorch wheel-index option; CUDA device or automatic selection | Not run on CUDA hardware |
| macOS Apple Silicon, CPU / MPS | Native ARM64 installer and automatic backend selection | Real model and native Metashape API smoke tests |
| Linux x64, CPU | Bash installer and venv support | Not run on a Linux machine |
| Intel Mac | Current PyTorch requirements do not target it | Not supported by this installer |

The external worker targets **64-bit Python 3.10–3.13**. These versions are intentionally
separate from the embedded UI version; Python 3.14 is not currently claimed as validated.
The CI workflow targets Windows, Linux, and macOS with 3.10 and 3.13. It does not exercise a
licensed native host or GPU on each operating system.

Saved-analysis locks use POSIX `flock` or Windows one-byte `msvcrt` locks. Archive arrays
are little-endian FP32 and path-independent. Windows locking and native host behavior
still need physical validation; Linux/network-drive concurrency is not claimed as tested.

## Existing installations

Load `metashape_scene_mask.py` from the extracted folder. Existing Scene Mask preferences,
model weights and compatible analysis archives are reused. The older group-based JSON
format remains readable. The interface saves individual class labels. Final masks alone
cannot supply missing predictions. See [Cache](CACHE.md) for moving saved analyses.
