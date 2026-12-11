"""The question put to a vision-language model, and how its answer is read.

Every model gets the same photo of a lit MoonBoard and the same words, which include the JSON
shape its answer must take. Its moves are scored exactly as the solver's are.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from flashbeta.beta import Hand, Move
from flashbeta.climber import Climber
from flashbeta.problem import Problem, Role

_HOLD = {"type": "string", "description": "A hold name such as D5: column letter, row number."}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "lit_holds": {
            "type": "array",
            "description": "Every lit hold in the photo.",
            "items": {
                "type": "object",
                "properties": {
                    "hold": _HOLD,
                    "role": {"type": "string", "enum": ["start", "hand", "finish"]},
                },
                "required": ["hold", "role"],
                "additionalProperties": False,
            },
        },
        "left_start": _HOLD,
        "right_start": _HOLD,
        "moves": {
            "type": "array",
            "description": "Every hand move in order, ending when the finish is held.",
            "items": {
                "type": "object",
                "properties": {"hand": {"type": "string", "enum": ["L", "R"]}, "hold": _HOLD},
                "required": ["hand", "hold"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["lit_holds", "left_start", "right_start", "moves"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Answer:
    """A model's answer: the lit holds it read, and its beta."""

    lit: dict[str, str]  # hold to role, as the model read them
    left_start: str
    right_start: str
    moves: tuple[Move, ...]


def _hold_list(problem: Problem) -> str:
    groups = (("start", Role.START), ("hand", Role.HAND), ("finish", Role.FINISH))
    parts = []
    for label, role in groups:
        names = [hold.id for hold in problem.holds if hold.role is role]
        if names:
            parts.append(f"{label} {', '.join(names)}")
    return "; ".join(parts)


def build_prompt(problem: Problem, climber: Climber, give_holds: bool = False) -> str:
    """The question for one problem. With give_holds the lit holds are listed in words too, so
    the answer tests sequencing alone rather than reading the photo as well."""
    lines = [
        f"This photo shows a MoonBoard with the 2016 hold set, overhanging at "
        f"{problem.angle_deg:g} degrees. One problem is lit: green lights mark the start "
        "holds, blue lights the holds for the hands, and red lights the finish.",
        "Holds are named by column and row, as printed on the board: columns A to K from left "
        "to right, rows 1 to 18 from the bottom up. The footholds on the kickboard at the "
        "bottom are not lit and may be used freely.",
        f"Work out how a climber {climber.height_cm:g} cm tall, with a "
        f"{climber.span_cm:g} cm arm span, would climb this problem using only its lit holds "
        "for the hands.",
        "Answer with: every lit hold and its role; the hold each hand starts on (both hands "
        "start on the same hold when there is one start hold); and every hand move in order, "
        "L or R and the hold, ending with the move that holds the finish. When the problem "
        "has two finish holds, end when both are held. Do not list the starting holds as moves.",
    ]
    if give_holds:
        lines.append(f"The lit holds are: {_hold_list(problem)}.")
    lines.append(
        "Reply with only a JSON object, and no other text, that follows this JSON Schema:\n"
        + json.dumps(SCHEMA, indent=1)
    )
    return "\n\n".join(lines)


def parse_answer(text: str) -> Answer | None:
    """The answer in a reply, or None when it holds no JSON in the shape asked for. Text around
    the JSON object, such as a code fence, is ignored."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        data = json.loads(text[start : end + 1])
        lit = {str(item["hold"]).upper(): str(item["role"]) for item in data["lit_holds"]}
        moves = tuple(
            Move(Hand(str(item["hand"]).upper()), str(item["hold"]).upper())
            for item in data["moves"]
        )
        return Answer(lit, str(data["left_start"]).upper(), str(data["right_start"]).upper(), moves)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def reading(problem: Problem, answer: Answer) -> tuple[int, int, int]:
    """How well the model read the lit holds: (found, missed, extra)."""
    truth = {hold.id for hold in problem.holds if hold.role is not Role.FOOT}
    seen = set(answer.lit)
    return len(truth & seen), len(truth - seen), len(seen - truth)
