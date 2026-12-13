# Configuration

`config.json` contains portable defaults. The UI exposes class selection, photo selection, device,
memory mode, thresholds, mask expansion, boolean operation, cache behavior and retries.
Settings are saved per user after Apply and can override these defaults on the next run.
Machine-specific Python and cache paths belong in the ignored `config.local.json`.

## Masking

| Setting | Default | Meaning |
|---|---:|---|
| `classes` | `[]` | Explicit checkpoint labels. A nonempty list overrides legacy group presets. |
| `operation` | `"union"` | `union`, `replace`, `subtract`, `intersect`, `xor`, `clear`, `invert`. See [Editing masks](MASK_EDITING.md). |
| `categories` | `["vegetation"]` | Enabled group IDs, one or more, from [Categories](CATEGORIES.md). |
| `tile_sizes` | `[768, 1536]` | Native-pixel crop sizes; each network input is independently resized. |
| `overlap` | `0.25` | Fraction shared by neighboring tiles. |
| `rotate_fine_tiles` | `true` | Also analyze a 90° view of each fine tile. |
| `mask_threshold` | `0.48` | Combined score threshold for all selected classes on tiles. |
| `global_threshold` | `0.60` | Threshold for the full-image context pass. |
| `expand_pixels` | `8` | Expansion radius at the reference resolution, or absolute radius when scaling is off. |
| `scale_expansion` | `true` | Scale the radius by the actual longest image edge. |
| `reference_edge` | `6000` | Reference longest edge in pixels. |
| `mask_grass`, `mask_flowers` | `true` | Include grass / flowers when Vegetation is selected; ignored for other-only selections. |

At long edges of 3000, 6000, 8256, and 12000 pixels, expansion 8 becomes 4, 8, 11,
and 16 pixels. Nonzero scaled expansion has a two-pixel minimum. Zero disables it.
The finishing step closes small gaps, preserves all initially masked pixels, and
expands their boundaries. It does not run the removed detail-recovery algorithm.

Scores are relative model outputs, not calibrated confidence percentages. Conservative
thresholds can miss selected objects; lower thresholds can remove useful neighboring surfaces.

For example, to keep vegetation and architecture while removing people, cars and light
supports, use `"categories": ["people", "cars", "streetlights", "poles"]`. Add
`"buildings"` only when buildings themselves should be excluded. All category switches
share the existing tile, threshold, expansion and orientation settings.

The earlier key `vegetation_threshold` remains a reader alias. New files use
`mask_threshold`; conflicting values are rejected. Unknown and duplicate classes/categories
are rejected before processing. An empty selection
is allowed only for clear/invert. The GUI stores explicit class labels; legacy flags are
used only when loading category-based JSON. **Vegetation only** restores all five plant classes.

## Reusable analysis

| Setting | Default | Meaning |
|---|---:|---|
| `cache_format` | `"all"` | All 150 saves individual binary masks and presets. Compact saves binary presets and your selection. Full stores all-class predictions. |
| `cache_mode` | `"reuse"` | `reuse`, `only`, `refresh`, or `off`. |
| `save_analysis` | `true` | Save the selected format; false still allows existing matches to be read. |
| `cache_limit_gb` | `0` | Automatic budget; a positive number sets a custom GiB limit. UI range 0.1–10240. |

Use a dedicated cache folder chosen in the interface or with `analysis_cache_directory`
in `config.local.json`. `SCENE_MASK_ANALYSIS_CACHE_DIR` changes its default location.
The model weight cache remains separate (`cache_directory` in local config).

Automatic uses half the available pool up to 32 GiB, with a free-space reserve.
See [Cache](CACHE.md) for the calculation. Quotas limit disk, not RAM. A cache entry may be large;
old unused entries are evicted first. Storage failures stop saving that analysis while
mask processing continues. **Manage cache** clears or trims saved data without changing
project masks. Cache behavior, portability and invalidation are detailed in [Cache](CACHE.md).

Full supports arbitrary categories and thresholds. Compact requires a saved selection and matching thresholds. All 150 combines individual masks at fixed thresholds. All formats allow expansion and boolean changes. Model
revision, processor contract, tile sizes/overlap/rotation and changed source content
require a new one. `only` reports misses without loading AI; `off` bypasses saved data.

## Resources and reliability

| Setting | Default | Meaning |
|---|---:|---|
| `device` | `"auto"` | `auto`, `cpu`, `mps`, or `cuda`. |
| `gpu_batch_size` | `2` | GPU inputs per call, 1–4. Memory errors reduce it before requesting a fresh CPU retry. |
| `cpu_threads` | `0` | Auto: up to 8 native PyTorch threads. A positive integer sets the explicit budget. |
| `preprocess_workers` | `1` | CPU preparation threads, 0–2. Zero runs preparation synchronously. |
| `worker_photo_limit` | `4` | Restart the worker after 1–16 photos. Use 1 for the shortest allocation lifetime. |
| `worker_timeout_seconds` | `1800` | Maximum time without a status update before the supervisor stops the worker. |
| `retry_failed_photos` | `true` | Retry interrupted/resource-failed photos once in a fresh CPU worker. |
| `max_image_pixels` | `200000000` | Reject larger source rasters before decoding. This is a guard, not a RAM guarantee. |
| `offline` | `false` | Restrict checkpoint loading to the existing model cache. |

One worker owns one model, and one model call executes at a time. CPU kernels still
use PyTorch's native threads. GPU concurrency uses batches rather than multiple model
owners. Preparation queues are bounded, and full-size photos are not prefetched.
Only a current-photo rollback copy is made in Metashape. The project still needs RAM
for its own imported masks; this intrinsic storage grows with the project.

The FP32 checkpoint, tile coverage, rotation pass, thresholds, and expansion remain
available. Different devices or batch sizes can introduce numerical rounding changes;
pixel-identical masks across all hardware are not promised.

`SCENE_MASK_DATA_DIR` and `SCENE_MASK_CACHE_DIR` override runtime directories,
which is useful for managed installations or isolated tests. No environment variable
disables GPU memory limits or asks PyTorch to ignore unsafe allocation thresholds.
