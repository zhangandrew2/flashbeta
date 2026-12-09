"""A boulder problem: a set of holds with positions, roles and a wall angle."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from flashbeta.board import (
    MOONBOARD_KICKBOARD_Y_CM,
    Point,
    moonboard_position,
    normalise_moonboard_id,
)
from flashbeta.errors import InvalidProblem


class Role(StrEnum):
    START = "start"
    HAND = "hand"
    FINISH = "finish"
    FOOT = "foot"


@dataclass(frozen=True)
class Hold:
    """One hold. Difficulty runs from 0 (a jug) to 1 (barely holdable).

    A hold that is better for one hand than the other can set difficulty_left and
    difficulty_right; either one falls back to `difficulty` when it is not given.
    """

    id: str
    position: Point
    role: Role = Role.HAND
    difficulty: float = 0.0
    difficulty_left: float | None = None
    difficulty_right: float | None = None

    def difficulty_for(self, left_hand: bool) -> float:
        specific = self.difficulty_left if left_hand else self.difficulty_right
        return self.difficulty if specific is None else specific


@dataclass(frozen=True)
class Problem:
    """Holds plus the wall angle, in degrees past vertical (0 vertical, 40 a standard MoonBoard)."""

    name: str
    holds: tuple[Hold, ...]
    angle_deg: float = 0.0
    board: str = "custom"
    kickboard_y_cm: float | None = None  # height of the kickboard footholds, if the wall has one

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for hold in self.holds:
            if hold.id in seen:
                raise InvalidProblem(f"Hold {hold.id} is listed twice. List each hold once.")
            seen.add(hold.id)
            for value in (hold.difficulty, hold.difficulty_left, hold.difficulty_right):
                if value is not None and not 0.0 <= value <= 1.0:
                    raise InvalidProblem(
                        f"Hold {hold.id} has difficulty {value}. "
                        "Use a value from 0 (jug) to 1 (barely holdable)."
                    )
        for label, found in (("start", self.starts), ("finish", self.finishes)):
            if not 1 <= len(found) <= 2:
                raise InvalidProblem(
                    f"A problem needs one or two {label} holds, but this one has {len(found)}."
                )

    @property
    def starts(self) -> tuple[Hold, ...]:
        return tuple(hold for hold in self.holds if hold.role is Role.START)

    @property
    def finishes(self) -> tuple[Hold, ...]:
        return tuple(hold for hold in self.holds if hold.role is Role.FINISH)


def _role(item: Mapping[str, Any]) -> Role:
    raw = str(item.get("role", Role.HAND.value)).lower()
    try:
        return Role(raw)
    except ValueError:
        valid = ", ".join(role.value for role in Role)
        raise InvalidProblem(
            f"Hold {item.get('id')} has role '{raw}'. Use one of: {valid}."
        ) from None


def _hold_from_dict(item: Mapping[str, Any], board: str) -> Hold:
    if "id" not in item:
        raise InvalidProblem("Every hold needs an 'id'.")
    hold_id = str(item["id"])
    try:
        if "x_cm" in item and "y_cm" in item:
            position = Point(float(item["x_cm"]), float(item["y_cm"]))
        elif board == "moonboard":
            hold_id = normalise_moonboard_id(hold_id)
            position = moonboard_position(hold_id)
        else:
            raise InvalidProblem(
                f"Hold {hold_id} needs x_cm and y_cm: board '{board}' has no built-in layout."
            )
        difficulty = float(item.get("difficulty", 0.0))
        by_hand = [
            None if item.get(key) is None else float(item[key])
            for key in ("difficulty_left", "difficulty_right")
        ]
    except (TypeError, ValueError):
        raise InvalidProblem(
            f"Hold {hold_id} has a position or difficulty that is not a number."
        ) from None
    return Hold(hold_id, position, _role(item), difficulty, by_hand[0], by_hand[1])


def problem_from_dict(data: Mapping[str, Any]) -> Problem:
    """Build a problem from the JSON layout shown in examples/."""
    if not isinstance(data, Mapping) or not isinstance(data.get("holds"), list):
        raise InvalidProblem("A problem file needs a 'holds' list.")
    board = str(data.get("board", "custom")).lower()
    try:
        angle = float(data.get("angle_deg", 0.0))
    except (TypeError, ValueError):
        raise InvalidProblem("angle_deg must be a number of degrees past vertical.") from None
    holds = tuple(_hold_from_dict(item, board) for item in data["holds"])
    return Problem(
        name=str(data.get("name", "untitled")),
        holds=holds,
        angle_deg=angle,
        board=board,
        kickboard_y_cm=_kickboard(data, board),
    )


def _kickboard(data: Mapping[str, Any], board: str) -> float | None:
    if "kickboard_y_cm" not in data:
        return MOONBOARD_KICKBOARD_Y_CM if board == "moonboard" else None
    value = data["kickboard_y_cm"]
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        raise InvalidProblem("kickboard_y_cm must be a number of centimetres, or null.") from None


def read_json(path: str | Path) -> Any:
    """Read a JSON file, turning a syntax error into a message for the person who wrote it."""
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise InvalidProblem(
            f"{path} is not valid JSON (line {error.lineno}). Fix the file and try again."
        ) from None


def load_problem(path: str | Path) -> Problem:
    return problem_from_dict(read_json(path))
