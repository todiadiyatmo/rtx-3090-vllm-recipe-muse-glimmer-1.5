"""The mounted overlays are the published ones, and all of their files import."""

import hashlib
import importlib
import os
from pathlib import Path

import pytest
import vllm

RECIPE = Path(__file__).resolve().parents[2] / "recipe"
OVERLAYS = [RECIPE / name for name in os.environ.get("OVERLAYS", "overlay-base:overlay-offload:overlay-int8").split(":")]


def _read_sums(overlay: Path) -> dict[str, str]:
    lines = (overlay / "SHA256SUMS").read_text().splitlines()
    return {path: digest for digest, path in (line.split("  ", 1) for line in lines)}


# A later overlay's copy of a file wins.
SUMS = {k: v for overlay in OVERLAYS for k, v in _read_sums(overlay).items()}


@pytest.mark.parametrize("overlay", OVERLAYS, ids=lambda path: path.name)
def test_sums_match_every_file(overlay):
    files = {
        str(p.relative_to(overlay)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (overlay / "vllm").rglob("*.py")
    }
    assert _read_sums(overlay) == files


@pytest.mark.parametrize("path", sorted(SUMS))
def test_file_is_mounted_and_imports(path):
    installed = Path(vllm.__file__).parents[1] / path
    assert hashlib.sha256(installed.read_bytes()).hexdigest() == SUMS[path]
    name = path.removesuffix(".py").replace("/", ".")
    module = importlib.import_module(name)
    assert Path(module.__file__) == installed
