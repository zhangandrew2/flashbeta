"""Name the colour of each hold, so one problem's holds can be picked out.

In most gyms every hold of a problem has the same colour. A hold's colour is read from the
pixels in its box that stand out from the wall around it, then named from its lightness, chroma
and hue in CIELAB. The thresholds were set by eye on one gym photo and are not yet measured.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

Lab = tuple[float, float, float]
Box = tuple[float, float, float, float]

MIN_CHROMA = 13.0  # below this a hold is black, grey or white
BLACK_BELOW = 35.0  # lightness, 0 to 100
WHITE_ABOVE = 78.0
# The upper hue bound, in degrees, of each colour name.
HUES = (
    (20, "pink"),
    (55, "red"),
    (80, "orange"),
    (110, "yellow"),
    (195, "green"),
    (230, "teal"),
    (305, "blue"),
    (335, "purple"),
    (360, "pink"),
)
NAMES = ("black", "grey", "white", "pink", "red", "orange", "yellow", "green", "teal")
NAMES += ("blue", "purple")
WALL_DIFFERENCE = 12.0  # a pixel this far from the wall colour (CIE76) belongs to the hold
INSET = 0.15  # ignore this fraction of the box on each side; the hold sits in the middle


def to_lab(image: np.ndarray) -> np.ndarray:
    """CIELAB of a BGR photo as float32, with lightness from 0 to 100."""
    return cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def colour_name(lab: Sequence[float]) -> str:
    """The everyday name of a CIELAB colour, such as red or grey."""
    lightness, a, b = (float(value) for value in lab)
    if np.hypot(a, b) < MIN_CHROMA:
        if lightness < BLACK_BELOW:
            return "black"
        return "white" if lightness > WHITE_ABOVE else "grey"
    hue = float(np.degrees(np.arctan2(b, a))) % 360
    return next(name for upper, name in HUES if hue < upper)


def occupancy(shape: tuple[int, ...], boxes: Sequence[Box]) -> np.ndarray:
    """Mask of the pixels inside any of the boxes."""
    mask = np.zeros(shape[:2], dtype=bool)
    for box in boxes:
        left, top, right, bottom = _pixels(box, shape)
        mask[top:bottom, left:right] = True
    return mask


def _pixels(box: Box, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    left, top, right, bottom = (round(value) for value in box)
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


def wall_colour(lab: np.ndarray, box: Box, occupied: np.ndarray) -> np.ndarray:
    """Median colour of the free wall in a margin around the box."""
    left, top, right, bottom = _pixels(box, lab.shape)
    margin = max(3, int(0.2 * max(right - left, bottom - top)))
    outer = _pixels((left - margin, top - margin, right + margin, bottom + margin), lab.shape)
    region = lab[outer[1] : outer[3], outer[0] : outer[2]]
    free = ~occupied[outer[1] : outer[3], outer[0] : outer[2]]
    free[top - outer[1] : bottom - outer[1], left - outer[0] : right - outer[0]] = False
    pixels = region[free] if free.sum() > 20 else region.reshape(-1, 3)
    return np.median(pixels, axis=0)


def hold_colour(lab: np.ndarray, box: Box, occupied: np.ndarray) -> Lab:
    """The hold's colour: the median of the pixels in its box that stand out from the wall.

    When most of those pixels are colourful, only the colourful ones count, so a red hold's
    shadow does not drag it towards black.
    """
    wall = wall_colour(lab, box, occupied)
    left, top, right, bottom = box
    inset_x, inset_y = (right - left) * INSET, (bottom - top) * INSET
    inner = (left + inset_x, top + inset_y, right - inset_x, bottom - inset_y)
    x1, y1, x2, y2 = _pixels(inner, lab.shape)
    crop = lab[y1:y2, x1:x2].reshape(-1, 3)
    if not len(crop):
        return float(wall[0]), float(wall[1]), float(wall[2])
    distance = np.linalg.norm(crop - wall, axis=1)
    held = crop[distance > WALL_DIFFERENCE]
    if len(held) < 0.15 * len(crop):
        held = crop[distance >= np.percentile(distance, 70)]
    vivid = held[np.hypot(held[:, 1], held[:, 2]) > MIN_CHROMA + 5]
    chosen = vivid if len(vivid) > 0.3 * len(held) else held
    lightness, a, b = np.median(chosen, axis=0)
    return float(lightness), float(a), float(b)
