"""Smoke tests: every module imports and settings load with sane defaults."""

import importlib
import sys

import pytest
from pydantic import ValidationError

from assembler.config import Settings

MODULES = [
    "assembler",
    "assembler.config",
    "assembler.schema",
    "assembler.tokenizer",
    "assembler.template",
    "assembler.budget",
    "assembler.scoring",
    "assembler.compress",
    "assembler.pack",
    "assembler.order",
    "assembler.assemble",
    "assembler.baselines",
    "eval",
    "eval.make_sessions",
    "eval.run_eval",
    "eval.metrics",
    "eval.llm",
    "eval.plots",
    "service",
    "service.api",
    "ui",
    "ui.app",
]


def test_python_version() -> None:
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    module = importlib.import_module(name)
    assert module.__doc__


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("MODEL_NAME", "CONTEXT_WINDOW", "DEFAULT_OUTPUT_RESERVE", "SEED", "CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    s = Settings()
    assert s.SEED == 42
    assert 0 <= s.DEFAULT_OUTPUT_RESERVE < s.CONTEXT_WINDOW


def test_settings_env_override_and_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTEXT_WINDOW", "8192")
    s = Settings()
    assert s.CONTEXT_WINDOW == 8192
    with pytest.raises(ValidationError):
        s.SEED = 7  # type: ignore[misc]


def test_settings_reject_reserve_ge_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTEXT_WINDOW", "100")
    monkeypatch.setenv("DEFAULT_OUTPUT_RESERVE", "100")
    with pytest.raises(ValidationError):
        Settings()
