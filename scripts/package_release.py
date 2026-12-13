"""Build a reproducible source ZIP using an explicit publication allowlist."""

import argparse
import ast
import hashlib
import stat
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT_FILES = {
    ".gitattributes",
    ".gitignore",
    "README.md",
    "CITATION.cff",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "requirements.txt",
    "config.json",
    "metashape_scene_mask.py",
    "setup_windows.bat",
    "setup_macos.command",
    "setup_linux.sh",
}
DOC_ASSETS = {
    "docs/assets/classes.png",
    "docs/assets/cache.png",
    "docs/assets/processing.png",
    "docs/assets/storage.svg",
}
SOURCE_TREES = {"scene_mask", "docs", "scripts", "tests", ".github"}
EXTENSIONS = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".txt"}
RUNTIME_DIRS = {
    "__pycache__",
    ".venv",
    "venv",
    "model-cache",
    "model_cache",
    "analysis-cache",
    "analysis_cache",
    "entries",
    "staging",
    ".locks",
}
RUNTIME_FILES = {
    "config.local.json",
    "last-run.json",
    "preferences.json",
    "status.json",
    "progress.json",
    ".scene-mask-cache.json",
}


def source_files(root):
    for name in sorted(ROOT_FILES):
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or unsafe source file: {name}")
        yield path
    for name in sorted(SOURCE_TREES):
        for path in sorted((root / name).rglob("*")):
            if (
                path.is_file()
                and not path.is_symlink()
                and (path.suffix in EXTENSIONS or path.relative_to(root).as_posix() in DOC_ASSETS)
                and not (set(path.relative_to(root).parts) & RUNTIME_DIRS)
                and path.name not in RUNTIME_FILES
            ):
                yield path


def version(root):
    tree = ast.parse((root / "scene_mask/__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("Package version not found")


def build(root, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for path in source_files(root):
        name = path.relative_to(root).as_posix()
        payload = path.read_bytes()
        if path.suffix != ".png":
            payload = payload.replace(b"\r\n", b"\n")
        if path.suffix == ".bat":
            payload = payload.replace(b"\n", b"\r\n")
        mode = 0o755 if path.suffix in {".command", ".sh"} else 0o644
        entries.append((name, payload, mode))
    manifest = "".join(
        f"{hashlib.sha256(payload).hexdigest()}  {name}\n" for name, payload, _ in entries
    )
    entries.append(("MANIFEST.sha256", manifest.encode("utf-8"), 0o644))
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, payload, mode in sorted(entries):
            info = ZipInfo("metashape-scene-mask/" + name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | mode) << 16
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, payload)
    return output


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target = args.output or root / "dist" / f"metashape-scene-mask-{version(root)}.zip"
    print(build(root, target.resolve()))


if __name__ == "__main__":
    main()
