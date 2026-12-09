"""Board geometry: where each hold sits on the wall plane, in centimetres."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from flashbeta.errors import InvalidProblem

MOONBOARD_COLUMNS = "ABCDEFGHIJK"
MOONBOARD_ROWS = 18
# Dimensions from Moon's panel template (Standard MoonBoard Template Guide, metric, v2).
# T-nuts are 20 cm apart in both directions within a panel. The board is three stacked panels
# of six rows each, and the rows either side of a panel join are 22 cm apart, not 20.
MOONBOARD_SPACING_CM = 20.0
MOONBOARD_ROWS_PER_PANEL = 6
MOONBOARD_PANEL_JOIN_EXTRA_CM = 2.0
# Each hold's LED sits 10 cm below its T-nut.
MOONBOARD_LED_DROP_CM = 10.0
# The kickboard's upper row of footholds is 17 cm below row 1, measured down the panels. The
# kickboard hangs vertically below an overhanging board, so treating it as part of the wall
# plane is an approximation.
MOONBOARD_KICKBOARD_Y_CM = -17.0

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


def moonboard_row_y(row: int) -> float:
    """Height of a row above row 1, in cm, allowing for the wider gaps at the panel joins."""
    joins_below = (row - 1) // MOONBOARD_ROWS_PER_PANEL
    return (row - 1) * MOONBOARD_SPACING_CM + joins_below * MOONBOARD_PANEL_JOIN_EXTRA_CM


def moonboard_position(hold_id: str) -> Point:
    """Position of a MoonBoard hold, with A1 at the origin (bottom-left)."""
    canonical = normalise_moonboard_id(hold_id)
    column = MOONBOARD_COLUMNS.index(canonical[0])
    return Point(column * MOONBOARD_SPACING_CM, moonboard_row_y(int(canonical[1:])))


def moonboard_led_position(hold_id: str) -> Point:
    """Position of the LED that lights up for a MoonBoard hold."""
    hold = moonboard_position(hold_id)
    return Point(hold.x, hold.y - MOONBOARD_LED_DROP_CM)


def moonboard_hold_id(column: int, row: int) -> str:
    """Hold id for a zero-based column and one-based row, such as (5, 5) -> "F5"."""
    return f"{MOONBOARD_COLUMNS[column]}{row}"
