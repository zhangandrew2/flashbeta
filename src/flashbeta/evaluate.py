"""Score predicted betas against betas read from video."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from flashbeta.beta import Hand, Move
from flashbeta.metrics import sequence_similarity
from flashbeta.problem import Problem


@dataclass(frozen=True)
class Case:
    """One recorded ascent: the problem and the moves the climber made."""

    key: str  # catalogue id of the problem
    problem: Problem
    truth: tuple[Move, ...]
    source: str = ""  # where the recording came from, such as a video id


@dataclass(frozen=True)
class Score:
    hands_and_holds: float
    holds_only: float
    exact: bool


@dataclass(frozen=True)
class Summary:
    """Averages over the cases a predictor answered, and how many it could not answer."""

    cases: int
    answered: int
    hands_and_holds: float
    holds_only: float
    exact: float

    def row(self, label: str) -> str:
        return (
            f"{label:<22} {self.answered:>4}/{self.cases:<4} "
            f"{self.hands_and_holds:>8.3f} {self.holds_only:>8.3f} {self.exact:>7.1%}"
        )


HEADER = f"{'method':<22} {'answered':>9} {'hand+hold':>8} {'holds':>8} {'exact':>7}"


def climb_moves(problem: Problem, moves: Sequence[Move]) -> tuple[Move, ...]:
    """The moves up to the point the climb is done.

    A climber matches the finish hold to complete a problem, and may readjust afterwards.
    Predictors stop when the finish is first held, so every sequence is cut there before
    comparing: at the first touch of a single finish hold, or when both of two are held.
    """
    finishes = {hold.id for hold in problem.finishes}
    reached: set[str] = set()
    kept = []
    for move in moves:
        kept.append(move)
        if move.hold in finishes:
            reached.add(move.hold)
            if len(finishes) == 1 or reached == finishes:
                break
    return tuple(kept)


def score(problem: Problem, predicted: Sequence[Move], truth: Sequence[Move]) -> Score:
    ours, theirs = climb_moves(problem, predicted), climb_moves(problem, truth)
    return Score(
        hands_and_holds=sequence_similarity(ours, theirs),
        holds_only=sequence_similarity(ours, theirs, ignore_hand=True),
        exact=ours == theirs,
    )


def evaluate(
    cases: Iterable[Case], predict: Callable[[Case], Sequence[Move] | None]
) -> tuple[Summary, list[tuple[Case, Score | None]]]:
    """Run a predictor over the cases. A predictor returns None when it has no answer."""
    results: list[tuple[Case, Score | None]] = []
    for case in cases:
        predicted = predict(case)
        results.append(
            (case, None if predicted is None else score(case.problem, predicted, case.truth))
        )
    scored = [s for _, s in results if s is not None]
    count = len(scored) or 1
    summary = Summary(
        cases=len(results),
        answered=len(scored),
        hands_and_holds=sum(s.hands_and_holds for s in scored) / count,
        holds_only=sum(s.holds_only for s in scored) / count,
        exact=sum(s.exact for s in scored) / count,
    )
    return summary, results


def load_cases(folder: Path, problem_for: Callable[[dict], Problem | None]) -> list[Case]:
    """Cases from a folder of extraction results, keeping only those that read as full ascents."""
    cases = []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        if not data.get("complete"):
            continue
        problem = problem_for(data)
        if problem is None:
            continue
        truth = tuple(Move(Hand(m["hand"]), m["hold"]) for m in data["moves"])
        key = str(data.get("catalogue_id") or data.get("problem"))
        cases.append(Case(key, problem, truth, str(data.get("video_id") or path.stem)))
    return cases
