"""The image still ships the files the overlays were made from."""

import hashlib
from pathlib import Path

import pytest
import vllm

RECIPE = Path(__file__).resolve().parents[2] / "recipe"
STOCK = [
    line.split("  ", 1)
    for overlay in ("overlay-base", "overlay-offload", "overlay-int8")
    for line in (RECIPE / overlay / "STOCK_SHA256SUMS").read_text().splitlines()
]


@pytest.mark.parametrize("digest, path", STOCK, ids=[path for _, path in STOCK])
def test_stock_file_is_unchanged(digest, path):
    installed = Path(vllm.__file__).parents[1] / path
    assert hashlib.sha256(installed.read_bytes()).hexdigest() == digest, (
        "Port the overlays to this image with tools/port.sh"
    )
