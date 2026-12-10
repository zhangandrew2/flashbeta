"""The holds command: find the holds in a photo of a gym wall and pick out one problem.

flashbeta holds WALL.jpg [--colour red | --at X,Y] [--out MARKED.jpg] [--json HOLDS.json]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from flashbeta.errors import FlashbetaError

GYM_HINT = (
    "Reading gym photos needs the optional gym packages. Install them with: uv sync --extra gym"
)


def _point(text: str) -> tuple[float, float]:
    try:
        x, y = (float(value) for value in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            "give the point as X,Y in pixels, such as 640,480"
        ) from None
    return x, y


def add_parser(commands: Any) -> None:
    command = commands.add_parser("holds", help="Find the holds in a photo of a gym wall.")
    command.add_argument("image", type=Path, help="Photo of a gym wall.")
    choice = command.add_mutually_exclusive_group()
    choice.add_argument("--colour", help="Pick out the problem with holds of this colour.")
    choice.add_argument(
        "--at", type=_point, metavar="X,Y", help="Pick out the problem of the hold at this pixel."
    )
    command.add_argument("--out", type=Path, help="Write the photo with the holds marked.")
    command.add_argument("--json", type=Path, help="Write every hold found as JSON.")
    command.add_argument(
        "--models", type=Path, default=Path("data/models"), help="Where to keep the detector."
    )
    command.add_argument(
        "--min-score", type=float, default=0.5, help="Detection threshold from 0 to 1."
    )


def load_detector(models: Path) -> Any:
    """The hold detector, downloaded into the models folder on first use."""
    from flashbeta.gym.detector import HoldDetector, ensure_model  # noqa: PLC0415

    return HoldDetector.load(ensure_model(models))


def _write_json(path: Path, image: Path, holds: Sequence[Any], picked: Sequence[Any]) -> None:
    index = {id(hold): number for number, hold in enumerate(holds)}
    payload = {
        "image": str(image),
        "holds": [hold.to_dict() for hold in holds],
        "picked": [index[id(hold)] for hold in picked],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def run(args: argparse.Namespace) -> int:
    try:
        import cv2  # noqa: PLC0415

        from flashbeta.gym import wall  # noqa: PLC0415
    except ImportError:
        raise FlashbetaError(GYM_HINT) from None
    image = cv2.imread(str(args.image))
    if image is None:
        raise FlashbetaError(f"Could not read {args.image} as an image.")
    try:
        detector = load_detector(args.models)  # read the photo first: this may download
    except ImportError:
        raise FlashbetaError(GYM_HINT) from None
    holds = wall.colour_holds(image, detector.detect(image, args.min_score))
    print(wall.summary(holds))
    picked = []
    if args.colour or args.at:
        colour = args.colour.lower() if args.colour else wall.hold_at(holds, *args.at).name
        picked = wall.pick(holds, colour)
        print(f"Picked {len(picked)} {colour} holds, numbered from the lowest.")
    if args.out:
        if not cv2.imwrite(str(args.out), wall.draw(image, holds, picked)):
            raise FlashbetaError(f"Could not write {args.out}. Use a .jpg or .png name.")
        print(f"Wrote {args.out}")
    if args.json:
        _write_json(args.json, args.image, holds, picked)
        print(f"Wrote {args.json}")
    return 0
