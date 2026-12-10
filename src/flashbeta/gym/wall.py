"""A gym wall read from one photo: its holds, their colours, and one problem picked out."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from flashbeta.errors import FlashbetaError
from flashbeta.gym.colour import NAMES, Lab, colour_name, hold_colour, occupancy, to_lab
from flashbeta.gym.detector import Detection

# BGR colours used to draw each colour name.
SWATCHES = {
    "black": (40, 40, 40),
    "grey": (150, 150, 150),
    "white": (250, 250, 250),
    "pink": (180, 105, 255),
    "red": (40, 40, 230),
    "orange": (0, 140, 255),
    "yellow": (0, 220, 255),
    "green": (60, 170, 60),
    "teal": (170, 160, 0),
    "blue": (220, 90, 20),
    "purple": (170, 50, 140),
}


@dataclass(frozen=True)
class WallHold:
    """A detected hold or volume with its colour."""

    detection: Detection
    colour: Lab
    name: str

    def to_dict(self) -> dict:
        return {
            "box": [round(value, 1) for value in self.detection.box],
            "score": round(self.detection.score, 3),
            "volume": self.detection.volume,
            "colour": self.name,
            "lab": [round(value, 1) for value in self.colour],
        }


def colour_holds(image: np.ndarray, detections: Sequence[Detection]) -> list[WallHold]:
    """Read the colour of every detected hold and volume in a BGR photo."""
    lab = to_lab(image)
    occupied = occupancy(image.shape, [found.box for found in detections])
    holds = []
    for found in detections:
        colour = hold_colour(lab, found.box, occupied)
        holds.append(WallHold(found, colour, colour_name(colour)))
    return holds


def hold_at(holds: Sequence[WallHold], x: float, y: float) -> WallHold:
    """The hold at a pixel, or the nearest one. Volumes are skipped."""
    candidates = [hold for hold in holds if not hold.detection.volume]
    if not candidates:
        raise FlashbetaError("No holds were found in this photo.")
    inside = [hold for hold in candidates if hold.detection.contains(x, y)]
    if inside:
        return min(inside, key=lambda hold: hold.detection.area)
    return min(candidates, key=lambda hold: np.hypot(*np.subtract(hold.detection.centre, (x, y))))


def pick(holds: Sequence[WallHold], colour: str) -> list[WallHold]:
    """Every hold of one colour, lowest first. Volumes are left out."""
    if colour not in NAMES:
        raise FlashbetaError(f"Unknown colour {colour!r}. Use one of: {', '.join(NAMES)}.")
    picked = [hold for hold in holds if not hold.detection.volume and hold.name == colour]
    return sorted(picked, key=lambda hold: -hold.detection.centre[1])


def summary(holds: Sequence[WallHold]) -> str:
    """Counts of holds, volumes and hold colours, for the terminal."""
    plain = [hold for hold in holds if not hold.detection.volume]
    volumes = len(holds) - len(plain)
    counts = ", ".join(f"{name} {n}" for name, n in Counter(h.name for h in plain).most_common())
    noun = "volume" if volumes == 1 else "volumes"
    return f"Found {len(plain)} holds and {volumes} {noun}.\nHold colours: {counts or 'none'}."


def draw(
    image: np.ndarray, holds: Sequence[WallHold], picked: Sequence[WallHold] = ()
) -> np.ndarray:
    """The photo with holds outlined in their colour.

    When a problem is picked, everything else is washed out and its holds are numbered from the
    lowest.
    """
    thickness = max(2, round(max(image.shape[:2]) / 400))
    if not picked:
        out = image.copy()
        for hold in holds:
            _outline(out, hold, thickness // 2 if hold.detection.volume else thickness)
        return out
    out = cv2.addWeighted(image, 0.35, np.full_like(image, 255), 0.65, 0)
    for number, hold in enumerate(picked, start=1):
        left, top, right, bottom = (round(value) for value in hold.detection.box)
        out[top:bottom, left:right] = image[top:bottom, left:right]
        _outline(out, hold, thickness)
        scale = thickness / 3
        cv2.putText(
            out, str(number), (left, max(top - thickness, 12)), cv2.FONT_HERSHEY_SIMPLEX,
            scale, (0, 0, 0), thickness, cv2.LINE_AA,
        )  # fmt: skip
    return out


def _outline(image: np.ndarray, hold: WallHold, thickness: int) -> None:
    left, top, right, bottom = (round(value) for value in hold.detection.box)
    cv2.rectangle(image, (left, top), (right, bottom), SWATCHES[hold.name], max(1, thickness))
