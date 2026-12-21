"""The Hugging Face Space folder: everything the Dockerfile copies is staged, nothing else."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from deploy.hf_space.make_space import HERE, ROOT, stage


def test_stage_has_what_the_dockerfile_copies(tmp_path: Path) -> None:
    out = tmp_path / "space"
    files = {p.relative_to(out).as_posix() for p in stage(out)}
    for src in re.findall(r"^COPY --chown=user (\S+) ", (HERE / "Dockerfile").read_text(), re.M):
        assert (out / src).exists(), src
    assert {"Dockerfile", "start.sh", "README.md", ".streamlit/config.toml",
            "ui/app.py", "data/splits.json"} <= files  # fmt: skip
    assert not any("__pycache__" in f or f.startswith(("results/", ".cache/")) for f in files)
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in card and "app_port: 7860" in card
    assert b"\r" not in (out / "start.sh").read_bytes()  # CRLF would break bash in Linux


def test_stage_refuses_the_project_folder() -> None:
    with pytest.raises(SystemExit):
        stage(ROOT / "staging")
