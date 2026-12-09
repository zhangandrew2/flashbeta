"""Board geometry: where each hold sits on the wall plane, in centimetres."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from flashbeta.errors import InvalidProblem

MOONBOARD_COLUMNS = "ABCDEFGHIJK"
MOONBOARD_ROWS = 18
# Moon's build guide marks the t-nut grid every 20 cm in both directions.
MOONBOARD_SPACING_CM = 20.0
# Kickboard footholds sit below row 1. One grid step is an approximation, not a measurement.
MOONBOARD_KICKBOARD_Y_CM = -20.0

_MOONBOARD_ID = re.compile(r"([A-K])([1-9]|1[0-8])")


@dataclass(frozen=True)
class Point:
    """A position on the wall plane. x grows to the right, y grows up the wall."""

    x: float
    y: float

    def distance_to(self, other: Point) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


def normalise_moonboard_id(hold_id: str) -> str:
    """Return the hold id in canonical form ("F5"), or raise if it is not on the board."""
    candidate = str(hold_id).strip().upper()
    if not _MOONBOARD_ID.fullmatch(candidate):
        raise InvalidProblem(
            f"'{hold_id}' is not a MoonBoard hold. Use a column A-K and a row 1-18, such as F5."
        )
    return candidate


def moonboard_position(hold_id: str) -> Point:
    """Position of a MoonBoard hold, with A1 at the origin (bottom-left)."""
    canonical = normalise_moonboard_id(hold_id)
    column = MOONBOARD_COLUMNS.index(canonical[0])
    row = int(canonical[1:]) - 1
    return Point(column * MOONBOARD_SPACING_CM, row * MOONBOARD_SPACING_CM)
