"""Track a climber's hands and feet through a video, in image pixels.

The pose model is MediaPipe's pose landmarker. Its model file is downloaded once into the
data directory. Tracks are plain data, so any other pose model can produce them.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flashbeta.board import Point
from flashbeta.errors import FlashbetaError

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)
MIN_VISIBILITY = 0.5

# MediaPipe landmark indices.
_LEFT = {"wrist": 15, "pinky": 17, "index": 19, "toe": 31, "elbow": 13}
_RIGHT = {"wrist": 16, "pinky": 18, "index": 20, "toe": 32, "elbow": 14}
LIMBS = ("left_hand", "right_hand", "left_foot", "right_foot")


@dataclass
class PoseTrack:
    """Per-limb positions over time, in pixels. A sample is None when the limb was not seen."""

    width: int
    height: int
    fps: float
    times: list[float] = field(default_factory=list)
    limbs: dict[str, list[Point | None]] = field(
        default_factory=lambda: {limb: [] for limb in LIMBS}
    )

    def samples(self, limb: str) -> list[tuple[float, Point | None]]:
        return list(zip(self.times, self.limbs[limb], strict=True))

    def to_json(self) -> str:
        return json.dumps(
            {
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
                "times": [round(t, 4) for t in self.times],
                "limbs": {
                    limb: [None if p is None else [round(p.x, 1), round(p.y, 1)] for p in points]
                    for limb, points in self.limbs.items()
                },
            }
        )

    @classmethod
    def from_json(cls, text: str) -> PoseTrack:
        data = json.loads(text)
        limbs = {
            limb: [None if p is None else Point(p[0], p[1]) for p in points]
            for limb, points in data["limbs"].items()
        }
        return cls(data["width"], data["height"], data["fps"], list(data["times"]), limbs)


def _seen(landmark: Any) -> bool:
    return getattr(landmark, "visibility", 1.0) >= MIN_VISIBILITY


def hand_point(
    landmarks: Sequence[Any], side: dict[str, int], width: int, height: int
) -> Point | None:
    """Where the hand grips: the middle of the knuckles, or past the wrist if they are hidden."""
    index, pinky, wrist, elbow = (landmarks[side[k]] for k in ("index", "pinky", "wrist", "elbow"))
    if _seen(index) and _seen(pinky):
        return Point((index.x + pinky.x) / 2 * width, (index.y + pinky.y) / 2 * height)
    if _seen(wrist) and _seen(elbow):
        # The palm is roughly a third of a forearm beyond the wrist.
        return Point(
            (wrist.x + (wrist.x - elbow.x) / 3) * width,
            (wrist.y + (wrist.y - elbow.y) / 3) * height,
        )
    return None


def foot_point(
    landmarks: Sequence[Any], side: dict[str, int], width: int, height: int
) -> Point | None:
    toe = landmarks[side["toe"]]
    return Point(toe.x * width, toe.y * height) if _seen(toe) else None


def limb_points(landmarks: Sequence[Any], width: int, height: int) -> dict[str, Point | None]:
    """All four limb positions for one frame's landmarks."""
    return {
        "left_hand": hand_point(landmarks, _LEFT, width, height),
        "right_hand": hand_point(landmarks, _RIGHT, width, height),
        "left_foot": foot_point(landmarks, _LEFT, width, height),
        "right_foot": foot_point(landmarks, _RIGHT, width, height),
    }


def ensure_model(directory: Path) -> Path:
    """Path to the pose model file, downloading it on first use."""
    path = directory / "pose_landmarker_heavy.task"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(MODEL_URL, path)  # noqa: S310
        except OSError:
            path.unlink(missing_ok=True)
            raise FlashbetaError(
                "Could not download the pose model. Check your connection and try again."
            ) from None
    return path


def _frames(video: Path, stride: int) -> Iterator[tuple[float, Any, int, int, float]]:
    import cv2  # noqa: PLC0415

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FlashbetaError(f"Could not open {video} as a video.")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    number = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if number % stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yield number / fps, rgb, frame.shape[1], frame.shape[0], fps
            number += 1
    finally:
        capture.release()


def track_video(video: Path, model: Path, *, stride: int = 1) -> PoseTrack:
    """Run the pose model over a video and return the limb tracks."""
    import mediapipe as mp  # noqa: PLC0415

    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    track: PoseTrack | None = None
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for time_s, rgb, width, height, fps in _frames(video, stride):
            if track is None:
                track = PoseTrack(width, height, fps / stride)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(time_s * 1000))
            found = result.pose_landmarks[0] if result.pose_landmarks else None
            points = limb_points(found, width, height) if found else dict.fromkeys(LIMBS)
            track.times.append(time_s)
            for limb in LIMBS:
                track.limbs[limb].append(points[limb])
    if track is None:
        raise FlashbetaError(f"{video} has no frames.")
    return track
