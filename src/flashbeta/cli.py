"""Command line: flashbeta solve PROBLEM.json --height 175 [--span 180] [--truth BETA.json]."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from flashbeta.beta import Beta, load_moves
from flashbeta.climber import Climber
from flashbeta.errors import FlashbetaError
from flashbeta.metrics import sequence_similarity
from flashbeta.problem import Problem, load_problem
from flashbeta.render import render_svg
from flashbeta.solver import solve


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flashbeta", description="Suggest a move sequence for a boulder problem."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    solve_cmd = commands.add_parser("solve", help="Find a hand sequence for one climber.")
    solve_cmd.add_argument("problem", type=Path, help="Problem file (JSON).")
    solve_cmd.add_argument("--height", type=float, required=True, help="Climber height in cm.")
    solve_cmd.add_argument("--span", type=float, help="Arm span in cm. Defaults to height.")
    solve_cmd.add_argument(
        "--truth", type=Path, help="A recorded beta (JSON) to score the result against."
    )
    solve_cmd.add_argument("--svg", type=Path, help="Write a diagram of the beta to this file.")
    return parser


def format_beta(problem: Problem, climber: Climber, beta: Beta) -> str:
    lines = [
        f"{problem.name} · {problem.board} · {problem.angle_deg:g}° · "
        f"climber {climber.height_cm:g} cm / span {climber.span_cm:g} cm",
        f"start  L {beta.left_start}  R {beta.right_start}",
    ]
    feet = beta.feet or (None,) * len(beta.moves)
    lines += [
        f"{number:>2}  {move.hand.value}  {move.hold:<5} feet: {foot or 'cut loose'}"
        for number, (move, foot) in enumerate(zip(beta.moves, feet, strict=True), start=1)
    ]
    lines.append(f"skipped: {', '.join(beta.skipped) if beta.skipped else 'none'}")
    lines.append(f"cost: {beta.cost:.2f}")
    return "\n".join(lines)


def _run_solve(args: argparse.Namespace) -> int:
    problem = load_problem(args.problem)
    climber = Climber(height_cm=args.height, span_cm=args.span)
    beta = solve(problem, climber)
    print(format_beta(problem, climber, beta))
    if args.svg:
        args.svg.write_text(render_svg(problem, beta))
        print(f"diagram: {args.svg}")
    if args.truth:
        truth = load_moves(args.truth)
        print(
            f"similarity to truth: {sequence_similarity(beta.moves, truth):.2f} "
            f"(hands and holds), "
            f"{sequence_similarity(beta.moves, truth, ignore_hand=True):.2f} (hold order only)"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run_solve(args)
    except FlashbetaError as error:
        print(f"flashbeta: {error}", file=sys.stderr)
    except OSError as error:
        name = error.filename or "the file"
        print(f"flashbeta: could not read {name}. Check the path and try again.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
