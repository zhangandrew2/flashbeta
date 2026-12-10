"""The label command: label photos of set gym problems in a page on this computer.

flashbeta label PHOTOS_DIR [--port 8765] [--no-browser]
"""

from __future__ import annotations

import argparse
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from flashbeta.errors import FlashbetaError
from flashbeta.gym.command import GYM_HINT, load_detector

HEIC_SUFFIXES = (".heic", ".heif")


def add_parser(commands: Any) -> None:
    command = commands.add_parser("label", help="Label photos of set gym problems.")
    command.add_argument("folder", type=Path, help="Folder of photos, one set problem each.")
    command.add_argument(
        "--models", type=Path, default=Path("data/models"), help="Where to keep the detector."
    )
    command.add_argument("--port", type=int, default=8765, help="Port for the local page.")
    command.add_argument("--no-browser", action="store_true", help="Do not open a browser.")


def prepare(folder: Path, make_detector: Callable[[], Any]) -> list[Path]:
    """Write a draft label for every photo that has none, and return all the photos."""
    import cv2  # noqa: PLC0415

    from flashbeta.gym import labels, wall  # noqa: PLC0415

    photos = labels.photos_in(folder)
    pending = [photo for photo in photos if not labels.label_path(photo).exists()]
    detector = make_detector() if pending else None
    for photo in pending:
        image = cv2.imread(str(photo))
        if image is None:
            print(f"Skipped {photo.name}: it could not be read as an image.")
            continue
        holds = wall.colour_holds(image, detector.detect(image))
        height, width = image.shape[:2]
        labels.save(labels.label_path(photo), labels.draft(photo.name, width, height, holds))
        found = sum(1 for hold in holds if not hold.detection.volume)
        print(f"{photo.name}: found {found} holds.")
    return photos


def heic_note(folder: Path) -> str:
    """A hint for iPhone photos, which OpenCV cannot read."""
    count = sum(1 for path in folder.iterdir() if path.suffix.lower() in HEIC_SUFFIXES)
    if not count:
        return ""
    return (
        f"Skipped {count} HEIC photos, which cannot be read here. Convert them first, for "
        "example on a Mac: mkdir converted && sips -s format jpeg *.HEIC --out converted"
    )


def run(args: argparse.Namespace) -> int:
    try:
        from flashbeta.gym import label_server  # noqa: PLC0415
    except ImportError:
        raise FlashbetaError(GYM_HINT) from None
    if not args.folder.is_dir():
        raise FlashbetaError(f"{args.folder} is not a folder of photos.")
    try:
        photos = prepare(args.folder, lambda: load_detector(args.models))
    except ImportError:
        raise FlashbetaError(GYM_HINT) from None
    note = heic_note(args.folder)
    if note:
        print(note)
    if not photos:
        raise FlashbetaError(f"No .jpg or .png photos in {args.folder}.")
    try:
        server = label_server.LabelServer(args.folder, args.port)
    except OSError:
        raise FlashbetaError(f"Port {args.port} is busy. Choose another with --port.") from None
    print(f"Labelling {len(photos)} photos at {server.url} . Press Ctrl-C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    print(f"Stopped. The labels are in {args.folder / 'labels'}.")
    return 0
