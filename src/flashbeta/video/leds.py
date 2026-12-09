"""Find a training board's lit LEDs in a video.

A board lights one LED per hold of the current problem: green for start holds, blue for
hand holds, red for the finish. Their positions on the wall are known exactly, so they
tell us where the camera is without anyone marking the image by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from flashbeta.board import Point
from flashbeta.errors import FlashbetaError
from flashbeta.problem import Role

LED_ROLES = {"green": Role.START, "blue": Role.HAND, "red": Role.FINISH}
# OpenCV hue runs 0-179. An LED is a small, saturated, bright blob.
_HUES = {"green": ((45, 90),), "blue": ((100, 130),), "red": ((0, 8), (172, 179))}
_MIN_SATURATION = 150
_MIN_VALUE = 150
_MIN_AREA_FRACTION = 6e-6  # of the image: about 12 px at 1080 x 1920
_MAX_AREA_FRACTION = 6e-4


@dataclass(frozen=True)
class Led:
    """One lit LED in the image, in pixels."""

    colour: str
    position: Point
    area: int

    @property
    def role(self) -> Role:
        return LED_ROLES[self.colour]


def median_frame(video: Path, samples: int = 25) -> Any:
    """The per-pixel median of frames spread across a video: the scene with the climber removed."""
    import cv2  # noqa: PLC0415

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FlashbetaError(f"Could not open {video} as a video.")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    try:
        for index in np.linspace(0, max(total - 1, 0), samples).astype(int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok:
                frames.append(frame)
    finally:
        capture.release()
    if not frames:
        raise FlashbetaError(f"{video} has no frames.")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def detect_leds(image: Any) -> list[Led]:
    """Lit LEDs in a BGR image, largest first within each colour."""
    import cv2  # noqa: PLC0415

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bright = (saturation >= _MIN_SATURATION) & (value >= _MIN_VALUE)
    pixels = image.shape[0] * image.shape[1]
    min_area, max_area = _MIN_AREA_FRACTION * pixels, _MAX_AREA_FRACTION * pixels
    kernel = np.ones((3, 3), np.uint8)
    leds: list[Led] = []
    for colour, ranges in _HUES.items():
        in_hue = np.zeros(hue.shape, dtype=bool)
        for low, high in ranges:
            in_hue |= (hue >= low) & (hue <= high)
        mask = cv2.dilate((in_hue & bright).astype(np.uint8), kernel)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        found = [
            Led(colour, Point(float(centroids[i][0]), float(centroids[i][1])), int(stats[i, 4]))
            for i in range(1, count)
            if min_area <= stats[i, 4] <= max_area
        ]
        leds += sorted(found, key=lambda led: -led.area)
    return leds
