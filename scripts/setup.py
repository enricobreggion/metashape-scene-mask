"""Create the external AI environment without modifying Metashape's Python."""

import argparse
import os
import platform
import struct
import subprocess
import sys
import venv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--torch-index-url", help="Optional official PyTorch wheel index, e.g. for CUDA"
    )
    args = parser.parse_args()
    if not (3, 10) <= sys.version_info[:2] <= (3, 13) or struct.calcsize("P") != 8:
        raise SystemExit("Use 64-bit Python 3.10, 3.11, 3.12, or 3.13")
    if sys.platform == "darwin" and platform.machine() != "arm64":
        raise SystemExit(
            "This installer requires Apple Silicon on macOS; Intel Mac is not supported"
        )
    root = Path(__file__).resolve().parents[1]
    environment = root / ".venv"
    venv.EnvBuilder(with_pip=True, symlinks=False).create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.check_call([str(python), "-m", "pip", "install", "--upgrade", "pip"])
    if args.torch_index_url:
        subprocess.check_call(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "torch>=2.6,<3",
                "--index-url",
                args.torch_index_url,
            ]
        )
    subprocess.check_call(
        [str(python), "-m", "pip", "install", "-r", str(root / "requirements.txt")]
    )
    print("\nSetup complete. In Metashape, run metashape_scene_mask.py")
    print("AI Python:", python)


if __name__ == "__main__":
    main()
