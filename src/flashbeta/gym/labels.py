"""Label files for gym photos: which holds make up the problem, and what each one is.

There is one JSON file per photo, in a labels folder next to the photos. A draft lists every
hold the detector found. Labelling marks the problem's holds, their types, the start and finish
holds, detections that are not holds, and holds the detector missed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from flashbeta.errors import FlashbetaError

VERSION = 1
PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png")
TYPES = ("jug", "crimp", "sloper", "pinch", "pocket", "foot")
ROLES = ("start", "finish")
SOURCES = ("detector", "added")
MAX_HOLDS = 2000
MAX_TEXT = 500


def photos_in(folder: Path) -> list[Path]:
    """The photos in a folder that can be labelled, by name."""
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in PHOTO_SUFFIXES
    )


def label_path(photo: Path) -> Path:
    return photo.parent / "labels" / f"{photo.stem}.json"


def draft(photo: str, width: int, height: int, holds: Sequence[Any]) -> dict:
    """A label file listing every detected hold, none of them in the problem yet."""
    return {
        "version": VERSION,
        "photo": photo,
        "width": width,
        "height": height,
        "problem": {"grade": "", "notes": ""},
        "seconds": 0,
        "holds": [
            {
                "box": [round(value, 1) for value in hold.detection.box],
                "source": "detector",
                "score": round(hold.detection.score, 3),
                "colour": hold.name,
                "volume": hold.detection.volume,
                "in_problem": False,
                "role": "",
                "type": "",
                "not_a_hold": False,
            }
            for hold in holds
        ],
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FlashbetaError(f"Label not saved: {message}.")


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _check_box(box: Any, width: int, height: int) -> list[float]:
    _require(isinstance(box, list) and len(box) == 4, "a hold's box needs four numbers")
    _require(all(_number(value) for value in box), "a hold's box needs four numbers")
    left, top, right, bottom = (float(value) for value in box)
    _require(0 <= left < right <= width, "a hold's box runs off the photo")
    _require(0 <= top < bottom <= height, "a hold's box runs off the photo")
    return [left, top, right, bottom]


def _check_hold(hold: Any, width: int, height: int) -> dict:
    _require(isinstance(hold, dict), "each hold must be an object")
    _require(hold.get("source") in SOURCES, "a hold's source must be detector or added")
    _require(hold.get("role", "") in ("", *ROLES), "a hold's role must be start or finish")
    _require(hold.get("type", "") in ("", *TYPES), f"a hold's type must be one of {TYPES}")
    flags = ("volume", "in_problem", "not_a_hold")
    _require(all(isinstance(hold.get(flag, False), bool) for flag in flags), "bad hold flags")
    score = hold.get("score")
    _require(score is None or _number(score), "a hold's score must be a number")
    return {
        "box": _check_box(hold.get("box"), width, height),
        "source": hold["source"],
        "score": score,
        "colour": str(hold.get("colour", ""))[:20],
        "volume": hold.get("volume", False),
        "in_problem": hold.get("in_problem", False),
        "role": hold.get("role", ""),
        "type": hold.get("type", ""),
        "not_a_hold": hold.get("not_a_hold", False),
    }


def validate(payload: Any, photo: str) -> dict:
    """The label if it is well formed, keeping only known fields."""
    _require(isinstance(payload, dict), "the label must be an object")
    _require(payload.get("version") == VERSION, f"the label version must be {VERSION}")
    _require(payload.get("photo") == photo, "the label belongs to another photo")
    width, height = payload.get("width"), payload.get("height")
    _require(isinstance(width, int) and isinstance(height, int), "the photo size is missing")
    _require(width > 0 and height > 0, "the photo size is missing")
    holds = payload.get("holds")
    _require(isinstance(holds, list) and len(holds) <= MAX_HOLDS, "the holds must be a list")
    problem = payload.get("problem", {})
    _require(isinstance(problem, dict), "the problem must be an object")
    seconds = payload.get("seconds", 0)
    _require(_number(seconds) and seconds >= 0, "the time spent must be a number")
    return {
        "version": VERSION,
        "photo": photo,
        "width": width,
        "height": height,
        "problem": {key: str(problem.get(key, ""))[:MAX_TEXT] for key in ("grade", "notes")},
        "seconds": round(float(seconds), 1),
        "holds": [_check_hold(hold, width, height) for hold in holds],
    }


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        raise FlashbetaError(f"{path} is not valid JSON.") from None


def save(path: Path, label: dict) -> None:
    """Write the label, replacing the old file only once the new one is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(label, indent=1) + "\n")
    partial.replace(path)


def progress(label: dict) -> dict:
    """How far a label has got. A photo is done when every problem hold has a type and the
    problem has a start and a finish."""
    problem = [h for h in label["holds"] if h["in_problem"] and not h["not_a_hold"]]
    typed = sum(1 for hold in problem if hold["type"])
    starts = sum(1 for hold in problem if hold["role"] == "start")
    finishes = sum(1 for hold in problem if hold["role"] == "finish")
    done = bool(problem) and typed == len(problem) and starts > 0 and finishes > 0
    return {
        "holds": len(problem),
        "typed": typed,
        "starts": starts,
        "finishes": finishes,
        "seconds": label.get("seconds", 0),
        "done": done,
    }
