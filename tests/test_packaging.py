"""Packaging invariants — metadata that silently drifts and ships wrong."""

import pathlib
import re

import forgettable

_PYPROJECT = pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml"


def _pyproject_field(name: str) -> str:
    text = _PYPROJECT.read_text()
    match = re.search(rf'^{name} = "([^"]+)"', text, re.M)
    assert match, f"{name} not found in pyproject.toml"
    return match.group(1)


def test_dunder_version_matches_pyproject():
    assert forgettable.__version__ == _pyproject_field("version")


def test_declared_urls_point_at_the_real_repository():
    """PyPI links must resolve — 'yourusername' shipped in 0.1.0."""
    assert "yourusername" not in _PYPROJECT.read_text()
