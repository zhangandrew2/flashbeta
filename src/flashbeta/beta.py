"""A beta: the ordered hand moves that climb a problem."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from flashbeta.errors import InvalidProblem
from flashbeta.problem import read_json


class Hand(StrEnum):
    LEFT = "L"
    RIGHT = "R"


@dataclass(frozen=True)
class Move:
    """One hand going to one hold."""

    hand: Hand
    hold: str


@dataclass(frozen=True)
class Beta:
    """Where the hands start, the moves in order, and the holds left unused.

    `feet` has one entry per move: the foothold supporting the position after that move,
    "kickboard", or None when the feet cut loose.
    """

    left_start: str
    right_start: str
    moves: tuple[Move, ...]
    cost: float = 0.0
    skipped: tuple[str, ...] = ()
    feet: tuple[str | None, ...] = ()


def moves_from_dicts(items: Iterable[Mapping[str, Any]]) -> tuple[Move, ...]:
    moves = []
    for number, item in enumerate(items, start=1):
        try:
            moves.append(Move(Hand(str(item["hand"]).upper()), str(item["hold"]).upper()))
        except (KeyError, TypeError, ValueError):
            raise InvalidProblem(
                f"Move {number} needs a 'hand' of L or R and a 'hold', "
                'for example {"hand": "L", "hold": "F8"}.'
            ) from None
    return tuple(moves)


def load_moves(path: str | Path) -> tuple[Move, ...]:
    """Read a recorded beta: a JSON object with a 'moves' list."""
    data = read_json(path)
    if not isinstance(data, Mapping) or not isinstance(data.get("moves"), list):
        raise InvalidProblem(f"{path} needs a 'moves' list.")
    return moves_from_dicts(data["moves"])
