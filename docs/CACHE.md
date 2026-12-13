# Reusable analysis cache

## Choose a save format

**Cache format** controls what you keep for each photo. **Analysis source** controls
whether the plugin may run AI when you click **Apply**. For a first run, enable
**Save analysis for reuse** and choose **Reuse saved analysis**.

| What do you want to change later? | Compact | All 150 | Full |
|---|---|---|---|
| Expansion or mask operation | Yes | Yes | Yes |
| Switch from Vegetation to Buildings & parts | Yes, both are presets | Yes | Yes |
| Try a new combination such as trees and cars | Only if saved together | Yes | Yes |
| Adjust Tile threshold or Global threshold | No | No | Yes |

The table assumes the same photos and analysis settings, with the original cache
still available. Lowering a threshold includes more possible detections. Increasing
expansion only grows areas already detected.

## How All 150 and Full differ

**All 150** saves a yes/no mask for each class. When you select a new combination,
a pixel is included if any of the selected masks includes it. The original selection
and built-in presets have their own masks, calculated together during analysis.

**Full** keeps the model's scores for every class in each view. It can add up the
scores before deciding which pixels to include. For example, if a pixel scores 0.30
for one class and 0.25 for another, neither reaches a threshold of 0.48 alone.
Together they score 0.55. Full includes that pixel, while combining two individual
All 150 masks misses it. This matters most around uncertain edges.

## Compact presets

**Compact** saves the original selection and these ready-made masks at the current
thresholds. It saves space by leaving out the remaining individual classes.

- Each of the seven main groups, excluding Other model classes
- Vegetation together with Buildings & parts
- Person, car, pole, streetlight and building as separate masks
- Car and van together

There is one custom selection per photo and threshold pair. Saving a new custom
selection at the same thresholds replaces the previous custom selection.

## Why did processing start again?

Every **Apply** checks the photos and builds masks, even when AI stays off.
Choose **Saved analysis only** to skip photos without a match. To fill gaps instead,
choose **Reuse saved analysis**. The progress window counts replays and AI photos separately.

If a photo is skipped or needs AI again, check the following.

1. **Cache folder and format.** Use the same folder and format as before. Changing
   the format does not convert existing entries. Only **All 150** looks for All 150
   entries. It can also use Full or a matching Compact entry. **Compact** and **Full**
   check their own format first, then each other.
2. **Selection and thresholds.** Compact needs a saved selection. Both Compact and
   All 150 need matching Tile and Global thresholds.
3. **Photo and views.** Editing the image or changing tile size, overlap or rotated
   views requires a fresh analysis. Renaming an unchanged photo is fine.
4. **Available space.** Check the run report for storage warnings. Older entries
   may have been removed to stay within the disk limit.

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

![Compact used 224–348 KiB per photo and All 150 used 588–920 KiB](assets/storage.svg)

In this [three-photo sample](TESTING.md#compact-storage-sample), each 5280 × 3956
photo used less than 1 MiB in All 150 and about 458 MB in Full. For a large batch,
try a few representative photos first and use the run report’s average size per
saved photo to estimate the space you need.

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
