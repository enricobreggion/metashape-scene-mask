# Installation

## Environment separation

Metashape runs the UI script using its embedded Python. An **external Python 3.10–3.13**
runs the AI worker in `.venv/`. Do not install PyTorch into Metashape's Python.
The GUI modules use only Metashape, its existing PySide binding, and the standard library.

Extract the entire release to a writable folder. Run the setup file from the README,
or use the explicit command:

```sh
python scripts/setup.py
```

This creates `.venv/` beside the launcher and installs the runtime requirements.
The installer does not change Metashape preferences, register startup scripts, or
modify existing projects.

On Linux, install the system package providing `venv` if your Python distribution
does not include it. On macOS, use a native ARM64 Python on Apple Silicon. On Windows,
use 64-bit Python and enable the Python launcher or add Python to PATH.

## CUDA

The ordinary PyPI torch wheel may differ by platform. For a CUDA installation, use
the command recommended by the [official PyTorch selector](https://pytorch.org/get-started/locally/)
for the machine and driver. The setup script accepts `--torch-index-url` to install
PyTorch from that official wheel index before the remaining requirements.

The selected Python must satisfy `torch>=2.6,<3` and `transformers==4.57.1`. If CUDA is
unavailable in that environment, Auto uses MPS on a supported Mac or otherwise CPU.
No NVIDIA GPU is required for CPU processing.

## Register the menu

1. Open a Metashape Professional 1.8.x or 2.x project.
2. Choose **Tools → Run Script** and select `metashape_scene_mask.py`.
3. Use **Scripts → Scene Mask**.

The launcher reloads the package from its own folder, so a second extracted copy does
not silently import an older UI module. Reload only after an active run has finished. The application-wide busy guard prevents
two plugin runs from starting together.

If Metashape only displays “Run script failed”, enable its rich Python console in
**Preferences → Advanced**, restart, and load the script again. The plugin does not
edit that preference automatically.

## Existing environments and offline use

Choose an existing compatible environment with the Python browse button, or use a
local `config.local.json`:

```json
{
  "python_executable": "/absolute/path/to/your/environment/bin/python",
  "cache_directory": "/absolute/path/to/an/existing/huggingface/cache"
}
```

On Windows, use the environment's `Scripts/python.exe`; JSON paths can use `/`.
These are machine-specific settings. `config.local.json` is ignored by Git and omitted
from release archives. Do not copy it to another computer.

After one successful model download, set `offline: true` in `config.json` if desired.
The same pinned checkpoint must exist in the selected Hugging Face cache. An empty
offline cache is a setup error, not a reason to repeatedly retry individual photos.

The current compatibility target and physical test coverage are in
[Compatibility](COMPATIBILITY.md). Host Python 3.8+ and worker Python 3.10–3.13 are
intentionally independent. The setup files never replace the host's bundled Python.

To move to a new computer, transfer the clean source archive and optionally the model
cache and the complete dedicated analysis-cache folder. See [Cache](CACHE.md). Recreate `.venv/`; Python environments are not portable across computers or OSes.

## Updating or uninstalling

Finish any active run, extract the new release, and reload its launcher. Existing
source photos and project masks are not migrated or rewritten. The previous model cache and user preferences are reused when available.

To uninstall, remove the source folder and optional per-user runtime directory listed
in the README. Imported masks remain in projects. No installer changes are made to
Metashape's application folder.
