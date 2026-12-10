"""The vision-baseline command: ask Claude or GPT for the beta from a board photo, and score it.

flashbeta vision-baseline EXTRACTIONS --catalogue DIR --videos DIR --provider claude --limit 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from flashbeta.errors import FlashbetaError, NoBetaFound


def add_parser(commands: Any) -> None:
    command = commands.add_parser(
        "vision-baseline", help="Ask Claude or GPT for the beta from a board photo."
    )
    command.add_argument("extractions", type=Path, help="Folder of extraction results.")
    command.add_argument("--catalogue", type=Path, required=True)
    command.add_argument("--videos", type=Path, required=True, help="Folder of the clips.")
    command.add_argument("--provider", choices=("claude", "gpt"), required=True)
    command.add_argument("--model", help="Model name. Defaults to the provider's flagship.")
    command.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
    command.add_argument("--limit", type=int, default=10, help="How many problems to ask about.")
    command.add_argument(
        "--budget", type=float, default=2.0, help="Stop before spending more than this, in USD."
    )
    command.add_argument(
        "--give-holds", action="store_true", help="List the lit holds in the question too."
    )
    command.add_argument("--height", type=float, default=166.0, help="Climber height in cm.")
    command.add_argument("--span", type=float, help="Arm span in cm. Defaults to height.")
    command.add_argument("--heldout", type=Path, help="Held-out solver predictions to compare.")
    command.add_argument("--cache", type=Path, default=Path("data/vlm"))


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
    from flashbeta.vlm import bench, claude, gpt  # noqa: PLC0415
    from flashbeta.vlm.task import build_prompt, price  # noqa: PLC0415

    provider = claude if args.provider == "claude" else gpt
    model = args.model or provider.DEFAULT_MODEL
    price(model, 0, 0)
    if args.limit < 1 or args.budget <= 0:
        raise FlashbetaError("Give a --limit of at least 1 and a --budget above 0.")
    cases = recorded_cases(args.extractions, args.catalogue)[: args.limit]
    climber = Climber(height_cm=args.height, span_cm=args.span)
    api = provider.client()
    mode = "holds" if args.give_holds else "photo"
    answers = args.cache / f"{model}-{args.effort}-{mode}"

    def ask(case: Any) -> Any:
        image = bench.photo(args.videos / f"{case.source}.mp4", args.cache / "frames")
        prompt = build_prompt(case.problem, climber, args.give_holds)
        reply = provider.ask(api, model, args.effort, image, prompt)
        print(f"{case.source}: {reply.input_tokens} in, {reply.output_tokens} out", flush=True)
        return reply

    outcomes = bench.run(cases, ask, model, answers, args.budget)
    solver, label = _solver(args, climber)
    question = "photo and hold list" if args.give_holds else "photo only"
    print(f"{model}, effort {args.effort}, {question}:")
    for line in bench.summarise(outcomes, model, solver, label):
        print(line)
    print(f"Answers are saved in {answers}.")
    return 0
