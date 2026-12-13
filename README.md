# Metashape Scene Mask

[![Source checks](https://github.com/enricobreggion/metashape-scene-mask/actions/workflows/ci.yml/badge.svg)](https://github.com/enricobreggion/metashape-scene-mask/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/code-MIT-14796e)](LICENSE)
[![Python](https://img.shields.io/badge/worker_Python-3.10–3.13-34558b)](docs/COMPATIBILITY.md)

**Mask objects across a photo set in Agisoft Metashape Professional.** Select trees,
cars, people, buildings or any of 150 scene classes. Run the model locally, then
reuse the analysis to change your selection without repeating inference.

**[Download the latest release](https://github.com/enricobreggion/metashape-scene-mask/releases/latest)** · [Installation](docs/INSTALLATION.md) · [Class list](docs/CATEGORIES.md) · [Test coverage](docs/TESTING.md) · [Report a bug](https://github.com/enricobreggion/metashape-scene-mask/issues/new/choose)

<p align="center">
  <a href="docs/assets/classes.png"><img src="docs/assets/classes.png" width="48%" alt="Scene Mask panel with the Vegetation group expanded and five classes selected"></a>
  <a href="docs/assets/cache.png"><img src="docs/assets/cache.png" width="48%" alt="Cache panel with All 150 selected and an automatic disk budget"></a>
</p>

*The plugin running in Qt 6 with a simulated project. Click either screenshot to enlarge it.*

## Quick start


1. Extract the **entire ZIP** into a writable folder. Keep the files together.
2. Install **64-bit Python 3.10–3.13** separately from Metashape.
3. Run the setup file for your system:

   | System | Setup |
   |---|---|
   | Windows x64 | Double-click `setup_windows.bat` |
   | macOS Apple Silicon | Open `setup_macos.command`, or run `zsh setup_macos.command` |
   | Linux x64 | Run `bash setup_linux.sh` |

4. In Metashape, use **Tools → Run Script** to load `metashape_scene_mask.py`.
5. Open **Scripts → Scene Mask**, choose the photos, and choose classes and an operation, then select **Apply**.
6. Review the masks in the Photo view and save the project.

The host adapter targets **Metashape Professional 1.8.x and 2.x** with embedded Python
3.8 or newer; the separate AI environment still uses Python 3.10–3.13. Older/newer API
styles and Qt enum layouts are adapted explicitly. Metashape Standard is not supported.
The ordinary macOS installer supports Apple Silicon;
Intel Macs are outside the current support target. Windows and Linux source paths and
installers are included; see the validation matrix before treating a platform as tested.

The first AI run downloads the model. Subsequent AI runs reuse its weight cache.
Saved analysis replay does not load the model at all. A 16 GB machine is a
reasonable starting point for large photographs, not a guarantee that every raster or
project will fit in memory. Start with **Auto** device and **Standard** memory mode; choose
**Low memory** if needed.

For setup details, CUDA wheels, offline use, and configuration, read
[Installation](docs/INSTALLATION.md) and [Configuration](docs/CONFIGURATION.md).
See [Compatibility](docs/COMPATIBILITY.md) for adapted and physically tested versions.

## Using the panel

Choose the target photos and mask operation above the three tabs. The status line
shows how the next run will use the cache.

- **Classes and mask** lets you search [150 classes](docs/CATEGORIES.md), select whole
  groups and tune thresholds and expansion. Start with a few representative images.
- **Cache** controls reuse, storage format, disk budget and offline conversion.
- [**Processing**](docs/assets/processing.png) contains the Python path, device, memory mode and retry option.

**Add** preserves existing exclusions. **Replace** rebuilds the mask and overwrites
manual edits. **Subtract** restores selected areas. See [Editing masks](docs/MASK_EDITING.md)
for intersection, XOR, removal and inversion. The panel stays open between runs.

## Reuse an analysis

**Start with All 150** if you want to change categories later. The AI checks all
150 classes together, even when you select only vegetation. The **Cache format**
determines what you can reuse.

| Format | What you can do later without running AI again | Disk use |
|---|---|---|
| **All 150** (default) | Pick any classes and combine their saved masks. Keep the same detection thresholds. | Low |
| **Compact** | Reuse your original selection or a [built-in preset](docs/CACHE.md#compact-presets) at the same thresholds. | Lowest |
| **Full** | Pick any classes and adjust how sensitive detection is. The plugin recalculates the mask from the saved scores. | Highest |

All three let you change mask expansion and switch between **Add**, **Subtract**
and **Replace**. Use **Full** if you want to experiment with detection thresholds
or [how the model combines weak detections](docs/CACHE.md#how-all-150-and-full-differ).

### Add buildings after masking vegetation

1. **First run** — In **Cache**, choose **All 150**, enable **Save analysis for reuse**
   and leave **Analysis source** on **Reuse saved analysis**. Select **Vegetation** and apply.
2. **Next run** — Keep **All 150**, the same photos and thresholds. Select only
   **Buildings & parts** and choose **Add to mask (union)** to keep the vegetation mask.
3. Set **Analysis source** to **Saved analysis only (never start AI)** and click **Apply**.
   Photos without a matching analysis are skipped and their masks stay unchanged.

The progress bar still moves while Scene Mask reads the cache and applies masks.
If the progress window shows **AI: 0**, no photos needed a new analysis.
[Cache settings, storage and troubleshooting →](docs/CACHE.md)

## Large batches and recovery

Each completed mask is imported before the worker starts the next photo. Every four
photos by default, the worker exits. The next worker loads the model only on demand. This trades
some reload overhead for a bounded lifetime of native CPU/GPU allocations.

If a worker crashes, the interrupted photo is retried once on CPU when retries are
enabled. Earlier imports are kept; later photos can continue. A permanently unreadable
photo is reported individually. Model setup errors stop the run with a clear error.

**Cancel keeps masks already imported.** Existing masks can be combined, rebuilt, subtracted, intersected, toggled, inverted or
removed for the processed cameras. A failing import restores only that
camera's previous mask. There is no batch-wide in-memory snapshot or batch-wide undo.

The project is **not saved automatically**. Worker recovery preserves imports in the
running Metashape session; it does not provide disk recovery after Metashape itself or
the operating system closes. Save the project after reviewing a run.

## Data and privacy

Inference runs locally. No photos, masks, or project files are uploaded by this plugin.
The model download uses Hugging Face. No RGB segmentation previews or copies of the
original photos are written to disk.

Per-user preferences, a bounded rotating log, a run report, the model cache, and optional analysis archives are stored
outside the source folder. The JSON run report lists failed photos, applied camera keys, cache hits, saved analyses
and model calls. Temporary job directories are removed at the end of the run.

- Windows: `%LOCALAPPDATA%/metashape-scene-mask/`
- macOS: `~/Library/Application Support/metashape-scene-mask/`
- Linux: `${XDG_DATA_HOME:-~/.local/share}/metashape-scene-mask/`

`last-run.log` and `last-run.json` are diagnostic files and may contain local paths or
photo names. Redact those details before sharing them in an issue.

## Development and distribution

```sh
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python -m ruff check .
python -m ruff format --check .
python scripts/package_release.py
```

The release packager uses an allowlist. It excludes environments, model weights, user
configuration, photos, masks, logs, caches, and local test output. Do not distribute
an installed `.venv` or manually zip a working folder containing private runtime data.

See [Architecture](docs/ARCHITECTURE.md), [Contributing](CONTRIBUTING.md), and
[Release preparation](docs/RELEASING.md).

## License and credits

Maintained by [@enricobreggion](https://github.com/enricobreggion).
The plugin was written with assistance from [OpenAI Codex](https://openai.com/codex/).

Cite the [software](CITATION.cff),
[Mask2Former and ADE20K](docs/REFERENCES.md) when using this project in research.

The plugin source is available under the [MIT license](LICENSE). Metashape is proprietary
software and is not included. Model weights and datasets have their own terms; the
checkpoint's model card labels its license **other**. This repository does not relicense
or bundle those weights. See [Third-party notices](THIRD_PARTY_NOTICES.md) and
[References](docs/REFERENCES.md).

This is an independent community project, not an official Agisoft, Meta, or Hugging Face product.
