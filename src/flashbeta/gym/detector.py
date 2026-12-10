"""Find climbing holds and volumes in a photo of a gym wall.

The detector is a YOLO26l model that andples fine-tuned on Blackcreed's Climbing Holds and
Volumes dataset (CC BY 4.0), from github.com/andples/climbing-hold-segmentation (MIT). It is
exported to ONNX, so it runs on ONNX Runtime without PyTorch, and is downloaded once.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from flashbeta.errors import FlashbetaError

MODEL_NAME = "hold-detector-v1.onnx"
MODEL_URL = (
    "https://github.com/zhangandrew2/flashbeta/releases/download/hold-detector-v1/" + MODEL_NAME
)
MODEL_SHA256 = "24eff554f835ae501e146fba7ba6490b87e3db9c4b676c9e9fd17818ce247b28"
INPUT_SIZE = 1280  # the model's fixed square input, in pixels
MIN_SCORE = 0.5  # the threshold its authors report results at
PAD = 114  # the grey the letterbox is filled with, as in training


@dataclass(frozen=True)
class Detection:
    """One hold or volume, as a box in image pixels."""

    box: tuple[float, float, float, float]  # left, top, right, bottom
    score: float
    volume: bool

    @property
    def centre(self) -> tuple[float, float]:
        left, top, right, bottom = self.box
        return (left + right) / 2, (top + bottom) / 2

    @property
    def area(self) -> float:
        left, top, right, bottom = self.box
        return (right - left) * (bottom - top)

    def contains(self, x: float, y: float) -> bool:
        left, top, right, bottom = self.box
        return left <= x <= right and top <= y <= bottom


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(directory: Path) -> Path:
    """Path to the detector, downloading and checking it on first use."""
    path = directory / MODEL_NAME
    if path.exists() and _sha256(path) == MODEL_SHA256:
        return path
    directory.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, partial)  # noqa: S310
    except OSError:
        partial.unlink(missing_ok=True)
        raise FlashbetaError(
            "Could not download the hold detector. Check your connection and try again."
        ) from None
    if _sha256(partial) != MODEL_SHA256:
        partial.unlink(missing_ok=True)
        raise FlashbetaError("The downloaded hold detector did not match. Try again.")
    partial.replace(path)
    return path


def letterbox(image: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float, int, int]:
    """Scale a photo to fit a square, centred on grey as in training.

    Returns the square, the scale applied, and the left and top padding in pixels.
    """
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_width, new_height = round(width * scale), round(height * scale)
    left = round((size - new_width) / 2 - 0.1)
    top = round((size - new_height) / 2 - 0.1)
    square = np.full((size, size, 3), PAD, dtype=np.uint8)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    square[top : top + new_height, left : left + new_width] = resized
    return square, scale, left, top


def decode(
    rows: np.ndarray,
    scale: float,
    offset: tuple[int, int],
    shape: tuple[int, ...],
    min_score: float = MIN_SCORE,
) -> list[Detection]:
    """Turn the model's rows (left, top, right, bottom, score, class) into photo boxes."""
    left, top = offset
    height, width = shape[:2]
    found = []
    for x1, y1, x2, y2, score, kind in rows:
        if score < min_score:
            continue
        box = (
            float(np.clip((x1 - left) / scale, 0, width)),
            float(np.clip((y1 - top) / scale, 0, height)),
            float(np.clip((x2 - left) / scale, 0, width)),
            float(np.clip((y2 - top) / scale, 0, height)),
        )
        found.append(Detection(box, float(score), volume=int(kind) == 1))
    return found


class HoldDetector:
    """Runs the detector on photos.

    The session is anything with ONNX Runtime's get_inputs() and run(), so tests can fake it.
    """

    def __init__(self, session: Any) -> None:
        self._session = session
        self._input = session.get_inputs()[0].name

    @classmethod
    def load(cls, path: Path) -> HoldDetector:
        import onnxruntime  # noqa: PLC0415

        return cls(onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"]))

    def detect(self, image: np.ndarray, min_score: float = MIN_SCORE) -> list[Detection]:
        """Holds and volumes in a BGR photo, strongest first."""
        square, scale, left, top = letterbox(image)
        rgb = square[:, :, ::-1].transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
        rows = self._session.run(None, {self._input: tensor})[0][0]
        return decode(rows, scale, (left, top), image.shape, min_score)
