"""EMNIST download, IDX parsing, and image preparation shared by app and scripts."""

from __future__ import annotations

import gzip
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DATASET_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
ARCHIVE = RAW_DIR / "emnist-gzip.zip"
DATASET = PROCESSED_DIR / "emnist_balanced.npz"
LABELS = PROCESSED_DIR / "labels.json"


def _idx_array(data: bytes) -> np.ndarray:
    if len(data) < 4 or data[:2] != b"\x00\x00":
        raise ValueError("Invalid IDX file")
    dtype_code, dimensions = data[2], data[3]
    if dtype_code != 8:
        raise ValueError(f"Unsupported IDX dtype {dtype_code}")
    shape = struct.unpack(f">{dimensions}I", data[4 : 4 + dimensions * 4])
    array = np.frombuffer(data, dtype=np.uint8, offset=4 + dimensions * 4)
    return array.reshape(shape).copy()


def download_archive() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if ARCHIVE.exists() and zipfile.is_zipfile(ARCHIVE):
        return
    temporary = ARCHIVE.with_suffix(".part")
    with requests.get(DATASET_URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    if not zipfile.is_zipfile(temporary):
        temporary.unlink(missing_ok=True)
        raise ValueError("The EMNIST download is not a valid ZIP archive")
    temporary.replace(ARCHIVE)


def _find_member(archive: zipfile.ZipFile, suffix: str) -> str:
    matches = [name for name in archive.namelist() if name.lower().endswith(suffix.lower())]
    if len(matches) != 1:
        raise ValueError(f"Expected one {suffix} in archive, found {len(matches)}")
    return matches[0]


def _load_gzip_member(archive: zipfile.ZipFile, suffix: str) -> np.ndarray:
    with archive.open(_find_member(archive, suffix)) as zipped:
        with gzip.GzipFile(fileobj=zipped) as packed:
            return _idx_array(packed.read())


def prepare_dataset() -> None:
    if DATASET.exists() and LABELS.exists():
        return
    download_archive()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        train_x = _load_gzip_member(archive, "emnist-balanced-train-images-idx3-ubyte.gz")
        train_y = _load_gzip_member(archive, "emnist-balanced-train-labels-idx1-ubyte.gz")
        test_x = _load_gzip_member(archive, "emnist-balanced-test-images-idx3-ubyte.gz")
        test_y = _load_gzip_member(archive, "emnist-balanced-test-labels-idx1-ubyte.gz")
        mapping_name = _find_member(archive, "emnist-balanced-mapping.txt")
        mapping = {}
        for line in archive.read(mapping_name).decode("ascii").splitlines():
            parts = line.split()
            mapping[int(parts[0])] = chr(int(parts[1]))
    # EMNIST's IDX pixels are stored transposed relative to normal viewing.
    train_x = np.transpose(train_x, (0, 2, 1)).copy()
    test_x = np.transpose(test_x, (0, 2, 1)).copy()
    if train_x.shape != (112800, 28, 28) or test_x.shape != (18800, 28, 28):
        raise ValueError(f"Unexpected EMNIST shapes: {train_x.shape}, {test_x.shape}")
    if sorted(mapping) != list(range(47)):
        raise ValueError("Expected 47 balanced character labels")
    np.savez_compressed(DATASET, train_x=train_x, train_y=train_y, test_x=test_x, test_y=test_y)
    LABELS.write_text(json.dumps([mapping[i] for i in range(47)], indent=2), encoding="utf-8")


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    prepare_dataset()
    with np.load(DATASET) as data:
        arrays = tuple(data[name] for name in ("train_x", "train_y", "test_x", "test_y"))
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    return *arrays, labels


def prepare_user_image(image: Image.Image) -> np.ndarray:
    """Match white-ink-on-black EMNIST input while preserving aspect ratio."""
    image = image.convert("L")
    # Both the demo canvas and example images have a black background.
    if float(np.asarray(image).mean()) > 127:
        image = ImageOps.invert(image)
    image = ImageOps.autocontrast(image)
    mask = image.point(lambda pixel: 255 if pixel > 30 else 0)
    box = mask.getbbox()
    if box is None:
        raise ValueError("No character found. Draw or upload a visible character.")
    image = image.crop(box)
    scale = 20 / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(size, Image.Resampling.LANCZOS)
    centered = Image.new("L", (28, 28), 0)
    centered.paste(image, ((28 - size[0]) // 2, (28 - size[1]) // 2))
    return np.asarray(centered, dtype=np.uint8)
