"""Put the same questions to any model through files, and score the answers it writes back.

Each problem's question is a photo and a text file in the run folder's questions/ folder.
Whoever answers, a person, a chat session, an agent or a model running locally, saves one JSON
file per problem in the run folder. Nothing here calls a model or a paid service.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from flashbeta.beta import Hand, Move
from flashbeta.climber import Climber
from flashbeta.errors import FlashbetaError
from flashbeta.evaluate import HEADER, Case, Score, evaluate, score
from flashbeta.vlm.task import Answer, build_prompt, parse_answer, reading

LONG_EDGE = 1568  # photos are scaled down to this, so every model sees the same pixels


@dataclass(frozen=True)
class Outcome:
    case: Case
    answer: Answer | None  # None when the reply is not the JSON asked for
    score: Score | None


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


def question_paths(folder: Path, case: Case) -> tuple[Path, Path]:
    """Where a case's photo and question text go."""
    questions = folder / "questions"
    return questions / f"{case.source}.jpg", questions / f"{case.source}.txt"


def answer_path(folder: Path, case: Case) -> Path:
    return folder / f"{case.source}.json"


def write_questions(
    cases: Sequence[Case],
    folder: Path,
    climber: Climber,
    give_holds: bool,
    make_photo: Callable[[Case], bytes],
) -> int:
    """Write each case's photo and question unless they are already there, and return how many
    were new. An answered question that would now read differently is refused, so an answer is
    never scored against a question it was not asked."""
    written = 0
    for case in cases:
        image, question = question_paths(folder, case)
        text = build_prompt(case.problem, climber, give_holds)
        asked = question.read_text() if question.exists() else None
        if asked == text and image.exists():
            continue
        if asked != text and answer_path(folder, case).exists():
            raise FlashbetaError(
                f"The answer for {case.source} in {folder} was given to a different question. "
                "Use a new --answers folder for these settings."
            )
        question.parent.mkdir(parents=True, exist_ok=True)
        if not image.exists():
            image.write_bytes(make_photo(case))
        question.write_text(text)
        written += 1
    return written


def load_answers(cases: Sequence[Case], folder: Path) -> list[Outcome]:
    """The cases answered so far, each with its answer read and scored."""
    outcomes = []
    for case in cases:
        path = answer_path(folder, case)
        if not path.exists():
            continue
        answer = parse_answer(path.read_text())
        result = score(case.problem, answer.moves, case.truth) if answer else None
        outcomes.append(Outcome(case, answer, result))
    return outcomes


def moves_from_codes(codes: Sequence[str]) -> tuple[Move, ...]:
    """Moves written as hand and hold, such as RJ7."""
    return tuple(Move(Hand(code[0]), code[1:]) for code in codes)


def summarise(
    outcomes: Sequence[Outcome],
    label: str,
    solver: Callable[[Case], Sequence[Move] | None],
    solver_label: str,
) -> list[str]:
    """Lines for the terminal: the model against the solver on the same problems, and how well
    the model read the lit holds."""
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
    unusable = sum(1 for o in outcomes if o.answer is None)
    return [
        HEADER,
        evaluate(cases, model_moves)[0].row(label[:22]),
        evaluate(cases, solver)[0].row(solver_label[:22]),
        f"Lit holds read: {found / lit:.0%} found, {missed} missed, {extra} that are not lit.",
        f"Unusable answers: {unusable} (not the JSON asked for).",
    ]
