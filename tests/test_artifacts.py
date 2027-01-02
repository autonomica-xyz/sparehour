"""Artifact image-validator coverage, including the mode-I rejection guard."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from sparehour.artifacts import ArtifactError, ArtifactStore


def test_image_validator_accepts_png(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    path = tmp_path / "ok.png"
    Image.new("RGB", (4, 4), (12, 34, 56)).save(path)

    store.validate(path, validator="image")


def test_image_validator_rejects_non_image(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    path = tmp_path / "not-an-image.bin"
    path.write_bytes(b"not an image")

    with pytest.raises(ArtifactError, match="not a decodable image"):
        store.validate(path, validator="image")


def test_image_validator_rejects_mode_i_tiff(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    path = tmp_path / "mode-i.tiff"
    image = Image.new("I", (2, 2))
    image.putpixel((0, 0), -(2**31))
    image.save(path, format="TIFF")

    with Image.open(path) as opened:
        assert opened.format == "TIFF"
        assert opened.mode == "I"

    with pytest.raises(ArtifactError, match="mode I is not accepted"):
        store.validate(path, validator="image")
