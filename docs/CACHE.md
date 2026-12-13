# Reusable analysis cache

## Choose a save format

**All 150** is the default for new installations. One inference pass per view
provides every class. The cache stores one binary mask per class at the current
thresholds and marks absent classes as empty. It also retains the initial selection
and Compact presets with their original joint scores. Any other combination uses
the union of the selected individual masks before closing and expansion. This can
miss pixels where several individually weak scores exceed the threshold together.
For example, scores of 0.30 and 0.25 both fall below 0.48, while their sum passes.
Use Full for joint scoring of arbitrary combinations or for changing thresholds.

**Compact** stores original-resolution binary
masks before gap closing and expansion, packed to one bit per pixel and compressed
without loss. It preserves the exact selected mask. Change expansion and boolean
operations freely. Computing the extra presets adds CPU work during the first run.

The saved selections include the current combination, the seven main groups
(excluding Other model classes), Vegetation together with Buildings & parts,
person, car, pole, streetlight, car plus van, and the single building class.
The combined preset is scored directly because combining separate masks can give
different results near boundaries. Compact stores one current custom combination
alongside presets per photo and threshold pair. Saving a different custom combination
at those thresholds replaces the previous custom slot.

**Full** keeps FP32 probabilities for every view and all 150 classes. Choose it for
arbitrary combinations or threshold adjustments. It requires substantially more disk.
Older formats remain readable. The save choice applies to new analyses. Existing full
archives stay usable and are not converted automatically. Use Run AI again with Compact
to write compact entries. To reclaim old space, first verify compact replay in a
separate cache folder, then clear the old folder through Manage cache if desired.

If no exact compact selection matches, the worker tries a compatible full archive.
Without either, Reuse runs AI again and Saved analysis only reports a miss.
A changed score threshold requires a matching compact entry or a full archive.

## Convert Full to All 150

Choose the desired thresholds and classes, then open **Manage cache → Convert Full to All 150**.
The external Python environment reads all compatible Full entries in the selected folder,
independently of the active photo selection. It uses each archive's original geometry.
It needs no source files, model weights or neural inference. Current classes are included
as an exact preset for newly created entries. Existing All 150 entries at these thresholds
are verified and reused. Compact entries cannot supply missing class probabilities.

By default Full entries stay available. To reclaim space, select **Delete each Full entry
after verification** and run the conversion. This discards adjustable scores for each
successfully verified destination. Failed or busy entries retain their Full data.
Conversion requires temporary headroom under the disk quota and never evicts other entries.
Cancel keeps completed work. Choose All 150 and Saved analysis only for replay without AI.
The regular replay workflow still checks the original photo fingerprint.

Changing image content, the neural view plan or score thresholds can require a new
analysis. Adjusting expansion and boolean operations requires no new inference.

## Adding another class

For example, first select Vegetation and enable **Save analysis for reuse**. On the next
run choose Buildings & parts and **Add to mask**. With **Reuse saved analysis** the
worker processes matching photos first, then runs AI only for missing or damaged entries.
Choose **Saved analysis only** to guarantee zero AI calls. A missing photo is reported
and its mask stays unchanged. Select both groups for **Replace** if you want to rebuild both.

The progress window counts cache matches, completed replays, AI photos and saves.
Multi-photo Reuse runs with saving enabled check source content and manifest presence first. Compact also checks selection membership. Read-only runs skip this preliminary scan. Full validation
happens on replay. A progress bar also runs during replay because the worker must decode
the views and compose the new mask. Each Apply starts a new worker even on a full hit.
The final estimate uses average bytes per newly saved photo. For example, 16 photos
at 440 MiB each need about 6.9 GiB. A 10 GiB custom limit allows some variation.
The cache can only reuse entries still present on disk.

## Controls

- **Save analysis for reuse**: save new complete analyses. Uncheck it to stop saving;
  existing matching analyses can still be read. It does not delete anything.
- **Automatic** uses half of the disk pool up to 32 GiB. The pool includes existing
  cache data and free space after a 512 MiB reserve. A second cap leaves another 3 GiB
  outside the automatic budget. The budget is recalculated when saving each photo.
- **Custom limit**: a disk budget in GiB (0.1–10240 in the interface). This controls
  saved analysis storage, not RAM or GPU memory.
- **Cache folder**: a dedicated empty folder or an existing Scene Mask analysis cache.
  The default is `analysis-cache/` under the per-user data folder in the README.
- **Manage cache**: display usage, trim to the chosen limit, or clear generated analyses.
  Project masks, source photos and model weights are kept. Entries in use are skipped.

| Analysis source | Behavior |
|---|---|
| Reuse saved analysis; analyze missing photos | Read a valid match; otherwise run AI and optionally save |
| Saved analysis only (never start AI) | Recompose matching photos; report missing, busy or corrupt entries without AI |
| Run AI again (ignore saved results) | Run AI even if a match exists; save the replacement only when saving is enabled |
| Do not use the analysis cache | Run AI without reading or writing saved analyses |

Replay runs in a separate worker with NumPy/Pillow/SciPy. It does not initialize Torch
or a GPU model. It still reads the original file to validate its content, decompresses
view predictions and composes a native-resolution mask on CPU. It is not instantaneous.
An installed worker environment is required even for replay. Clear and Invert operate
directly inside Metashape and do not need that environment or the source file contents.

## Disk use and cleanup

In Full mode, saving all predictions adds compression and disk I/O to the first analysis. Large,
high-resolution photos can consume hundreds of MiB or several GiB each, depending on
view count and compression. The size is not a fixed number of bytes per megapixel.
The cache avoids one full-resolution raster per semantic class and reads one saved
view at a time; it does not hold an entire archive in RAM.

Older unused analyses are evicted first when space is needed. If one photo cannot fit,
or the folder is unwritable or the disk reserve would be crossed, saving stops for that
photo while masking continues. The run report records the storage warning. An undersized
cache may require AI again later; increase the limit if the whole collection should stay.
With saving disabled, no automatic trimming is performed; use Manage cache when needed.

Only complete per-photo entries are reused. Interrupted writes are removed on later cache
maintenance; a fully written staged entry can be recovered. Checksum, shape and bounded
decompression checks reject damaged data. Locks protect active entries and serialize quota
updates. Use a local disk: concurrent shared-network filesystems have not been validated.

## Matching and portability

A key includes the original file's SHA-256, byte count and raster size, the pinned model
revision, processor contract and view settings. Editing a source or changing tile size,
overlap or rotated views requires a new analysis. Renaming or copying an unchanged file
does not. For Full, category selection, thresholds, expansion, mask operation and compute backend
do not change the key. Cache reuse retains the numerical predictions of the original
backend; a new analysis on another backend may have rounding differences.

To transfer analyses, copy the complete dedicated cache folder after processing ends,
then select it on the other computer. Install the plugin environment there and provide
the identical source files. Model weights use a separate Hugging Face cache. Old plugin
versions did not save these predictions, so their final masks cannot supply this archive.

Archives contain derived information from photographs. Treat them as project data when
sharing or distributing files. They are excluded from the release ZIP.
