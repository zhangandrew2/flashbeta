"""Read the MoonBoard 2016 problem set published with Duh and Chang's MoonBoardRNN.

Their repository (github.com/jrchang612/MoonBoardRNN, Apache-2.0) ships a scrape of about
30,000 problems and a rating of every hold for each hand. Neither file is copied into this
repository: this module reads them from wherever you downloaded them.
"""

from __future__ import annotations

import csv
import pickle
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from flashbeta.beta import Hand, Move
from flashbeta.board import MOONBOARD_KICKBOARD_Y_CM, moonboard_hold_id, moonboard_position
from flashbeta.errors import InvalidProblem
from flashbeta.problem import Hold, Problem, Role

MOONBOARD_ANGLE_DEG = 40.0
_MAX_SCORE = 9.0  # the published ratings run from 0 (unusable with that hand) to 9 (easy)
_ROLE_KEYS = (("start", Role.START), ("mid", Role.HAND), ("end", Role.FINISH))


class _DataOnly(pickle.Unpickler):
    """Loads plain data and refuses anything that would import or run code."""

    def find_class(self, module: str, name: str) -> Any:
        raise InvalidProblem(
            "This file contains more than plain data, so it was not loaded. "
            "Use the problem scrape from the MoonBoardRNN repository."
        )


def slug(name: str) -> str:
    """A name reduced to lower-case words joined by hyphens, for matching titles to problems."""
    return re.sub(r"[^a-z0-9]+", "-", unquote(name).lower().replace("’", "'")).strip("-")


def load_scrape(path: str | Path) -> dict[str, Mapping[str, Any]]:
    """The raw scrape: problem id to a record with url, start, mid, end, grade and so on."""
    with Path(path).open("rb") as handle:
        try:
            data = _DataOnly(handle).load()
        except (pickle.UnpicklingError, EOFError, AttributeError, ValueError, IndexError):
            raise InvalidProblem(f"{path} is not a readable problem scrape.") from None
    if not isinstance(data, dict):
        raise InvalidProblem(f"{path} is not a problem scrape.")
    return data


def catalogue_from_scrape(raw: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Problem records with only what the solver needs. Setter details are left behind."""
    catalogue = []
    for problem_id, record in raw.items():
        holds = [
            {"id": moonboard_hold_id(int(column), int(row) + 1), "role": role.value}
            for key, role in _ROLE_KEYS
            for column, row in record.get(key, ())
        ]
        title = unquote(str(record.get("url", "")).rsplit("/", 1)[-1])
        catalogue.append(
            {
                "id": str(problem_id),
                "slug": slug(title),
                "name": title.replace("-", " "),
                "grade": record.get("grade"),
                "benchmark": bool(record.get("is_benchmark")),
                "repeats": int(record.get("repeats") or 0),
                "holds": holds,
            }
        )
    return catalogue


def load_hold_scores(left_csv: str | Path, right_csv: str | Path) -> dict[str, tuple[float, float]]:
    """Per-hold difficulty for (left hand, right hand), from 0 (easy) to 1 (unusable)."""
    by_hand = []
    for path in (left_csv, right_csv):
        scores: dict[str, float] = {}
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if not row.get("Difficulties"):
                    continue
                hold_id = moonboard_hold_id(int(row["X_coord"]), int(row["Y_coord"]) + 1)
                scores[hold_id] = 1.0 - min(int(row["Difficulties"]), _MAX_SCORE) / _MAX_SCORE
        by_hand.append(scores)
    left, right = by_hand
    return {hold_id: (left[hold_id], right[hold_id]) for hold_id in left.keys() & right.keys()}


def load_betamove_predictions(path: str | Path) -> dict[str, tuple[Move, ...]]:
    """Hand sequences predicted by BetaMove for the benchmark problems, keyed by problem id.

    The file lists tokens such as "F7-LH". Each hand's first token is where it starts, so only
    the tokens after that are moves.
    """
    with Path(path).open("rb") as handle:
        try:
            data = _DataOnly(handle).load()
        except (pickle.UnpicklingError, EOFError, AttributeError, ValueError, IndexError):
            raise InvalidProblem(f"{path} is not a readable BetaMove prediction file.") from None
    predictions = {}
    for problem_id, tokens in data.items():
        started: set[Hand] = set()
        moves = []
        for token in tokens:
            hold, _, hand_code = str(token).partition("-")
            hand = Hand.LEFT if hand_code.upper().startswith("L") else Hand.RIGHT
            if hand in started:
                moves.append(Move(hand, hold.upper()))
            started.add(hand)
        predictions[str(problem_id)] = tuple(moves)
    return predictions


def to_problem(
    record: Mapping[str, Any], scores: Mapping[str, tuple[float, float]] | None = None
) -> Problem:
    """A catalogue record as a solvable problem, with per-hand hold difficulty when available."""
    holds = []
    for item in record["holds"]:
        left, right = (scores or {}).get(item["id"], (None, None))
        both = [value for value in (left, right) if value is not None]
        holds.append(
            Hold(
                id=item["id"],
                position=moonboard_position(item["id"]),
                role=Role(item["role"]),
                difficulty=min(both) if both else 0.0,
                difficulty_left=left,
                difficulty_right=right,
            )
        )
    return Problem(
        name=str(record.get("name", "untitled")),
        holds=tuple(holds),
        angle_deg=MOONBOARD_ANGLE_DEG,
        board="moonboard",
        kickboard_y_cm=MOONBOARD_KICKBOARD_Y_CM,
    )


def find(catalogue: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """The record whose name matches, preferring benchmarks and then the most repeated."""
    wanted = slug(name)
    matches = [record for record in catalogue if record["slug"] == wanted]
    matches.sort(key=lambda record: (not record["benchmark"], -record["repeats"]))
    return matches[0] if matches else None


class Catalogue:
    """Imported problems and hold ratings, saved as two JSON files in a folder."""

    PROBLEMS = "problems.json"
    SCORES = "hold_scores.json"

    def __init__(self, records: list[dict[str, Any]], scores: Mapping[str, tuple[float, float]]):
        self.records = records
        self.scores = dict(scores)

    def save(self, folder: str | Path) -> None:
        import json  # noqa: PLC0415

        target = Path(folder)
        target.mkdir(parents=True, exist_ok=True)
        (target / self.PROBLEMS).write_text(json.dumps(self.records))
        (target / self.SCORES).write_text(json.dumps(self.scores))

    @classmethod
    def load(cls, folder: str | Path) -> Catalogue:
        from flashbeta.problem import read_json  # noqa: PLC0415

        source = Path(folder)
        if not (source / cls.PROBLEMS).exists():
            raise InvalidProblem(
                f"No problem catalogue in {source}. Run 'flashbeta moonboard2016 import' first."
            )
        scores = read_json(source / cls.SCORES) if (source / cls.SCORES).exists() else {}
        return cls(read_json(source / cls.PROBLEMS), {k: tuple(v) for k, v in scores.items()})

    def problem(self, name: str) -> Problem:
        record = find(self.records, name)
        if record is None:
            raise InvalidProblem(
                f"No MoonBoard 2016 problem called '{name}' in the catalogue. Check the spelling."
            )
        return to_problem(record, self.scores)


def recorded_cases(extractions: str | Path, catalogue_folder: str | Path) -> list:
    """Complete extractions in a folder, each paired with its catalogue problem."""
    from flashbeta.evaluate import load_cases  # noqa: PLC0415

    catalogue = Catalogue.load(catalogue_folder)
    by_id = {record["id"]: record for record in catalogue.records}

    def problem_for(data: dict) -> Problem | None:
        record = by_id.get(str(data.get("catalogue_id"))) or find(
            catalogue.records, str(data.get("problem_name") or data.get("problem"))
        )
        return to_problem(record, catalogue.scores) if record else None

    cases = load_cases(Path(extractions), problem_for)
    if not cases:
        raise InvalidProblem(f"No complete extractions found in {extractions}.")
    return cases
