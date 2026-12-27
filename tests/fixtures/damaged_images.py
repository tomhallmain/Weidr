"""Damaged image files for tests of image loading and prevalidation."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image


def write_jpeg(path: Path) -> None:
    """A complete, noisy 64x64 JPEG."""
    rng = random.Random(0)
    img = Image.frombytes("RGB", (64, 64), bytes(rng.randrange(256) for _i in range(64 * 64 * 3)))
    img.save(path, format="JPEG", quality=95)


def write_truncated_jpeg(path: Path, cut: int = 500) -> None:
    """The image of :func:`write_jpeg` with its last *cut* bytes removed."""
    write_jpeg(path)
    data = path.read_bytes()
    path.write_bytes(data[:-cut])
