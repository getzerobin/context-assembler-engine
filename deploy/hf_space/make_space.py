"""Stage the files of the Hugging Face Space (Docker SDK) in one folder, ready to upload.

    python deploy/hf_space/make_space.py OUT_DIR
    hf upload <user>/<space> OUT_DIR . --repo-type space

The Space gets the app's packages, the evaluation sessions for the Research inspector tab,
and this folder's Dockerfile, start.sh, README.md (the Space card) and .streamlit config.
Tests, results, caches and the raw HotpotQA download are left out.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGES = ("assembler", "eval", "service", "ui")
DATA = ("sessions.jsonl", "splits.json")
SPACE_FILES = ("Dockerfile", "start.sh", "README.md", ".streamlit")
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")


def stage(out: Path) -> list[Path]:
    """Copy everything the Space needs into ``out`` (emptied first); returns the files."""
    if out.resolve() in (ROOT, *ROOT.parents) or ROOT in out.resolve().parents:
        raise SystemExit(f"choose a folder outside the project, not {out}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for pkg in PACKAGES:
        shutil.copytree(ROOT / pkg, out / pkg, ignore=SKIP)
    shutil.copy2(ROOT / "pyproject.toml", out / "pyproject.toml")
    (out / "data").mkdir()
    for name in DATA:
        if (ROOT / "data" / name).exists():
            shutil.copy2(ROOT / "data" / name, out / "data" / name)
    shutil.copytree(ROOT / "tests" / "fixtures", out / "tests" / "fixtures", ignore=SKIP)
    for name in SPACE_FILES:
        src = HERE / name
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, out / name)
    return sorted(p for p in out.rglob("*") if p.is_file())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    files = stage(Path(sys.argv[1]))
    size = sum(p.stat().st_size for p in files) / 2**20
    print(f"staged {len(files)} files, {size:.1f} MB, in {sys.argv[1]}")
