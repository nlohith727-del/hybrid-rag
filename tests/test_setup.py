"""Smoke tests to verify Phase 1 project setup and environment."""

from __future__ import annotations

import sys

import pytest

from rag_engine import APP_NAME, __version__, get_package_info

pytestmark = pytest.mark.unit


def test_python_version_is_3_11() -> None:
    """Verify the active interpreter is Python 3.11."""
    assert sys.version_info.major == 3
    assert sys.version_info.minor == 11


def test_get_package_info() -> None:
    """Verify the rag_engine package imports and returns expected metadata."""
    info = get_package_info()

    assert info["name"] == APP_NAME
    assert info["version"] == __version__
    assert info["version"] == "0.1.0"
