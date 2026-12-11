"""The vision-baseline command: put board photos to a vision-language model through files, then
score its answers against the recorded climbs and the solver.

flashbeta vision-baseline EXTRACTIONS --catalogue DIR --videos DIR --answers DIR --limit 10

The first run writes a photo and a question per problem into DIR/questions. Any model can
answer: save each answer, as JSON, to DIR/<name>.json, then run the command again to score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from flashbeta.errors import FlashbetaError, NoBetaFound


def add_parser(commands: Any) -> None:
    command = commands.add_parser(
        "vision-baseline", help="Score a vision model's beta, read from board photos."
    )
    command.add_argument("extractions", type=Path, help="Folder of extraction results.")
    command.add_argument("--catalogue", type=Path, required=True)
    command.add_argument("--videos", type=Path, required=True, help="Folder of the clips.")
    command.add_argument(
        "--answers", type=Path, required=True, help="Folder for this run's questions and answers."
    )
    command.add_argument("--limit", type=int, default=10, help="How many problems to ask about.")
    command.add_argument(
        "--give-holds", action="store_true", help="List the lit holds in the question too."
    )
    command.add_argument("--height", type=float, default=166.0, help="Climber height in cm.")
    command.add_argument("--span", type=float, help="Arm span in cm. Defaults to height.")
    command.add_argument("--heldout", type=Path, help="Held-out solver predictions to compare.")
    command.add_argument(
        "--frames",
        type=Path,
        default=Path("data/vlm/frames"),
        help="Where board photos made from the clips are kept.",
    )


def _solver(args: argparse.Namespace, climber: Any) -> tuple[Any, str]:
    from flashbeta.solver import solve  # noqa: PLC0415
    from flashbeta.vlm.bench import moves_from_codes  # noqa: PLC0415

    if args.heldout:
        held_out = json.loads(args.heldout.read_text())
        return (
            lambda case: (
                moves_from_codes(held_out[case.source]["pred"]) if case.source in held_out else None
            )
        ), "solver, held out"

    def fitted(case: Any) -> Any:
        try:
            return solve(case.problem, climber).moves
        except NoBetaFound:
            return None

    return fitted, "solver, fitted"


def run(args: argparse.Namespace) -> int:
    from flashbeta.climber import Climber  # noqa: PLC0415
    from flashbeta.moonboard2016 import recorded_cases  # noqa: PLC0415
    from flashbeta.vlm import bench  # noqa: PLC0415

    if args.limit < 1:
        raise FlashbetaError("Give a --limit of at least 1.")
    cases = recorded_cases(args.extractions, args.catalogue)[: args.limit]
    climber = Climber(height_cm=args.height, span_cm=args.span)
    bench.write_questions(
        cases,
        args.answers,
        climber,
        args.give_holds,
        lambda case: bench.photo(args.videos / f"{case.source}.mp4", args.frames),
    )
    outcomes = bench.load_answers(cases, args.answers)
    print(f"{len(outcomes)} of {len(cases)} problems answered in {args.answers}.")
    if len(outcomes) < len(cases):
        print(
            f"Each question is a photo and a text file in {args.answers / 'questions'}. "
            f"Save each answer as {args.answers}/<name>.json, then run this again."
        )
    if outcomes:
        solver, label = _solver(args, climber)
        question = "photo and hold list" if args.give_holds else "photo only"
        print(f"{args.answers.name}, {question}:")
        for line in bench.summarise(outcomes, args.answers.name, solver, label):
            print(line)
    return 0
