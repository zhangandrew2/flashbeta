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
# OpenCV hue runs 0-179.
_HUES = {"green": ((40, 95),), "blue": ((95, 140),), "red": ((0, 10), (168, 179))}
# An LED is a small spot that is far more vivid than what surrounds it. "Glow" is saturation
# times brightness. A top-hat filter keeps only spots smaller than the spot size below, so the
# edge of a large coloured area (a crash pad, a volume) is not mistaken for a row of LEDs.
_MIN_CONTRAST = 45  # how far a spot's glow must stand above its surroundings, 0-255
_MIN_AREA_PX = 4
_MAX_AREA_FRACTION = 6e-4  # of the image
_SPOT_SIZE_FRACTION = 1 / 30  # of the shorter image side: larger than any LED appears
_KEEP_PER_COLOUR = 14  # strongest candidates kept; registration weeds out the false ones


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
    """Candidate LEDs in a BGR image, strongest first within each colour.

    Deliberately generous: a far-off or dim board gives faint LEDs, and other coloured things
    in the gym will be picked up too. Registration keeps only those that fit the board.
    """
    import cv2  # noqa: PLC0415

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0]
    glow = (hsv[..., 1].astype(np.float32) * hsv[..., 2].astype(np.float32) / 255).astype(np.uint8)
    size = max(15, int(min(image.shape[:2]) * _SPOT_SIZE_FRACTION) | 1)
    spot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    peak = cv2.morphologyEx(glow, cv2.MORPH_TOPHAT, spot)
    max_area = _MAX_AREA_FRACTION * hue.size
    kernel = np.ones((3, 3), np.uint8)
    leds: list[Led] = []
    for colour, ranges in _HUES.items():
        in_hue = np.zeros(hue.shape, dtype=bool)
        for low, high in ranges:
            in_hue |= (hue >= low) & (hue <= high)
        mask = cv2.dilate((in_hue & (peak > _MIN_CONTRAST)).astype(np.uint8), kernel)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        found = []
        for i in range(1, count):
            if not _MIN_AREA_PX <= stats[i, 4] <= max_area:
                continue
            strength = float(peak[labels == i].sum())
            centre = Point(float(centroids[i][0]), float(centroids[i][1]))
            found.append((strength, Led(colour, centre, int(stats[i, 4]))))
        found.sort(key=lambda item: -item[0])
        leds += [led for _, led in found[:_KEEP_PER_COLOUR]]
    return leds
