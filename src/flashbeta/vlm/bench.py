"""Run a model over recorded ascents: one photo per problem, every answer kept, spending capped.

Answers are saved as they arrive, so a rerun costs nothing for problems already asked, and an
interrupted run picks up where it stopped.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from flashbeta.beta import Hand, Move
from flashbeta.evaluate import HEADER, Case, Score, evaluate, score
from flashbeta.vlm.task import Answer, Reply, parse_answer, price, reading

LONG_EDGE = 1568  # photos are scaled down to this, so every model sees the same pixels


@dataclass(frozen=True)
class Outcome:
    case: Case
    reply: Reply
    answer: Answer | None
    score: Score | None
    cached: bool


def photo(video: Path, frames: Path) -> bytes:
    """The board with the climber removed, as JPEG bytes, made once per video."""
    import cv2  # noqa: PLC0415

    from flashbeta.video.leds import median_frame  # noqa: PLC0415

    path = frames / f"{video.stem}.jpg"
    if not path.exists():
        image = median_frame(video)
        scale = LONG_EDGE / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path.read_bytes()


def _load(path: Path) -> Reply | None:
    return Reply(**json.loads(path.read_text())) if path.exists() else None


def _store(path: Path, reply: Reply) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataclasses.asdict(reply), indent=1) + "\n")


def run(
    cases: Sequence[Case],
    ask: Callable[[Case], Reply],
    model: str,
    answers: Path,
    budget: float,
    report: Callable[[str], None] = print,
) -> list[Outcome]:
    """Ask about each case in turn, reusing saved answers.

    Before each new question it stops if the average cost so far would take spending past
    the budget.
    """
    price(model, 0, 0)  # an unknown price fails before anything is spent
    outcomes, costs = [], []
    for case in cases:
        path = answers / f"{case.source}.json"
        reply = _load(path)
        cached = reply is not None
        if reply is None:
            expected = sum(costs) / len(costs) if costs else 0.0
            if sum(costs) + expected > budget:
                report(f"Stopped at the ${budget:.2f} budget, with ${sum(costs):.2f} spent.")
                break
            reply = ask(case)
            _store(path, reply)
            costs.append(reply.cost(model))
        answer = None if reply.stop else parse_answer(reply.text)
        result = score(case.problem, answer.moves, case.truth) if answer else None
        outcomes.append(Outcome(case, reply, answer, result, cached))
    return outcomes


def moves_from_codes(codes: Sequence[str]) -> tuple[Move, ...]:
    """Moves written as hand and hold, such as RJ7."""
    return tuple(Move(Hand(code[0]), code[1:]) for code in codes)


def summarise(
    outcomes: Sequence[Outcome],
    model: str,
    solver: Callable[[Case], Sequence[Move] | None],
    solver_label: str,
) -> list[str]:
    """Lines for the terminal: the model against the solver on the same problems, the cost,
    and how well the model read the lit holds."""
    answers: Mapping[str, Answer | None] = {o.case.source: o.answer for o in outcomes}
    cases = [o.case for o in outcomes]

    def model_moves(case: Case) -> Sequence[Move] | None:
        answer = answers[case.source]
        return answer.moves if answer else None

    found = missed = extra = 0
    for outcome in outcomes:
        if outcome.answer:
            counts = reading(outcome.case.problem, outcome.answer)
            found, missed, extra = found + counts[0], missed + counts[1], extra + counts[2]
    lit = (found + missed) or 1
    stops = [o.reply.stop for o in outcomes if o.reply.stop]
    spent = sum(o.reply.cost(model) for o in outcomes)
    new = sum(1 for o in outcomes if not o.cached)
    return [
        HEADER,
        evaluate(cases, model_moves)[0].row(model[:22]),
        evaluate(cases, solver)[0].row(solver_label[:22]),
        f"Lit holds read: {found / lit:.0%} found, {missed} missed, {extra} that are not lit.",
        f"Unusable answers: {len(stops)} ({', '.join(sorted(set(stops))) or 'none'}).",
        f"Cost of all {len(outcomes)} answers: ${spent:.2f}, ${spent / (len(outcomes) or 1):.3f} "
        f"per problem; {new} asked this run, the rest reused.",
    ]
