"""Command line entry point.

flashbeta solve PROBLEM.json --height 175 [--span 180] [--truth BETA.json] [--svg OUT.svg]
flashbeta solve --catalogue DIR --name "an easy problem" --height 175
flashbeta moonboard2016 import --scrape FILE --left-scores CSV --right-scores CSV --out DIR
flashbeta extract VIDEO --catalogue DIR --name "an easy problem" --out RESULT.json
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from flashbeta.beta import Beta, load_moves
from flashbeta.climber import Climber
from flashbeta.errors import FlashbetaError, InvalidProblem
from flashbeta.metrics import sequence_similarity
from flashbeta.moonboard2016 import Catalogue, catalogue_from_scrape, load_hold_scores, load_scrape
from flashbeta.problem import Problem, load_problem
from flashbeta.render import render_svg
from flashbeta.solver import solve


def _add_problem_source(command: argparse.ArgumentParser) -> None:
    command.add_argument("problem", type=Path, nargs="?", help="Problem file (JSON).")
    command.add_argument("--catalogue", type=Path, help="Folder of imported MoonBoard problems.")
    command.add_argument("--name", help="Problem name to look up in the catalogue.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flashbeta", description="Suggest a move sequence for a boulder problem."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    solve_cmd = commands.add_parser("solve", help="Find a hand sequence for one climber.")
    _add_problem_source(solve_cmd)
    solve_cmd.add_argument("--height", type=float, required=True, help="Climber height in cm.")
    solve_cmd.add_argument("--span", type=float, help="Arm span in cm. Defaults to height.")
    solve_cmd.add_argument(
        "--truth", type=Path, help="A recorded beta (JSON) to score the result against."
    )
    solve_cmd.add_argument("--svg", type=Path, help="Write a diagram of the beta to this file.")

    board_cmd = commands.add_parser("moonboard2016", help="Work with the MoonBoard 2016 set.")
    board_actions = board_cmd.add_subparsers(dest="action", required=True)
    import_cmd = board_actions.add_parser("import", help="Build a problem catalogue.")
    import_cmd.add_argument("--scrape", type=Path, required=True, help="MoonBoardRNN scrape file.")
    import_cmd.add_argument("--left-scores", type=Path, help="Left-hand hold ratings (CSV).")
    import_cmd.add_argument("--right-scores", type=Path, help="Right-hand hold ratings (CSV).")
    import_cmd.add_argument("--out", type=Path, required=True, help="Folder to write to.")

    extract_cmd = commands.add_parser("extract", help="Read the beta used in a video.")
    extract_cmd.add_argument("video", type=Path, help="Video of one ascent, fixed camera.")
    _add_problem_source(extract_cmd)
    extract_cmd.add_argument("--out", type=Path, help="Write the result to this JSON file.")
    extract_cmd.add_argument(
        "--models", type=Path, default=Path("data/models"), help="Where to keep the pose model."
    )
    extract_cmd.add_argument("--stride", type=int, default=1, help="Use every Nth frame.")
    return parser


def _problem_from_args(args: argparse.Namespace) -> Problem:
    if args.problem is not None:
        return load_problem(args.problem)
    if args.catalogue is None or args.name is None:
        raise InvalidProblem("Give a problem file, or both --catalogue and --name.")
    return Catalogue.load(args.catalogue).problem(args.name)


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
    problem = _problem_from_args(args)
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


def _run_import(args: argparse.Namespace) -> int:
    records = catalogue_from_scrape(load_scrape(args.scrape))
    scores = {}
    if args.left_scores and args.right_scores:
        scores = load_hold_scores(args.left_scores, args.right_scores)
    Catalogue(records, scores).save(args.out)
    benchmarks = sum(record["benchmark"] for record in records)
    print(f"{len(records)} problems ({benchmarks} benchmarks), {len(scores)} rated holds")
    print(f"catalogue: {args.out}")
    return 0


def _run_extract(args: argparse.Namespace) -> int:
    try:
        from flashbeta.video.extract import extract_from_video, save_extraction  # noqa: PLC0415
    except ImportError:
        raise FlashbetaError(
            "Reading video needs the optional video packages. Install them with: "
            "uv sync --extra video"
        ) from None
    problem = _problem_from_args(args)
    result = extract_from_video(args.video, problem, model_dir=args.models, stride=args.stride)
    print(f"{problem.name}: board located to {result.registration.error_cm:.1f} cm")
    print(f"start  L {result.beta.left_start}  R {result.beta.right_start}")
    for number, move in enumerate(result.beta.moves, start=1):
        print(f"{number:>2}  {move.hand.value}  {move.hold}")
    for issue in result.issues:
        print(f"check: {issue}")
    if args.out:
        save_extraction(result, args.out, {"video": args.video.name})
        print(f"result: {args.out}")
    return 0


_RUNNERS = {"solve": _run_solve, "moonboard2016": _run_import, "extract": _run_extract}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _RUNNERS[args.command](args)
    except FlashbetaError as error:
        print(f"flashbeta: {error}", file=sys.stderr)
    except OSError as error:
        name = error.filename or "the file"
        print(f"flashbeta: could not read {name}. Check the path and try again.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
