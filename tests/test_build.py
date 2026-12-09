"""The static site bundles exactly the dependency versions the tests run on."""

from __future__ import annotations

import importlib.util
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _build_site():
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_site_bundles_the_installed_engine_versions():
    pins = dict(p.split("==") for p in _build_site().bundled_pins())
    assert set(pins) == {"pokerkit", "treys"}
    for name, pinned in pins.items():
        assert version(name) == pinned, f"{name}: site bundles {pinned}, tests ran {version(name)}"
