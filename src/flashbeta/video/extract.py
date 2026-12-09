"""From a video of a climb to the beta the climber used."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flashbeta.beta import Hand, Move
from flashbeta.problem import Problem, Role
from flashbeta.video.homography import Homography
from flashbeta.video.leds import detect_leds, median_frame
from flashbeta.video.pose import PoseTrack, ensure_model, track_video
from flashbeta.video.register import Registration, register_from_leds
from flashbeta.video.usage import Contact, ExtractedBeta, UsageSettings, detect_contacts

_LIMB = {Hand.LEFT: "left_hand", Hand.RIGHT: "right_hand"}
MIN_VISIBLE = 0.3


@dataclass(frozen=True)
class Extraction:
    """What one video shows, and whether it is trustworthy enough to use as ground truth."""

    problem: str
    beta: ExtractedBeta
    contacts: dict[Hand, list[Contact]]
    visible: dict[Hand, float]
    registration: Registration
    issues: tuple[str, ...]
    notes: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "complete": self.complete,
            "issues": list(self.issues),
            "notes": list(self.notes),
            "start": {"L": self.beta.left_start, "R": self.beta.right_start},
            "moves": [{"hand": m.hand.value, "hold": m.hold} for m in self.beta.moves],
            "contacts": {
                hand.value: [
                    {"hold": c.hold, "start_s": round(c.start_s, 2), "end_s": round(c.end_s, 2)}
                    for c in contacts
                ]
                for hand, contacts in self.contacts.items()
            },
            "visible": {hand.value: round(share, 3) for hand, share in self.visible.items()},
            "registration": {
                "error_cm": round(self.registration.error_cm, 2),
                "matched": self.registration.matched,
                "expected": self.registration.expected,
                "matrix": [list(row) for row in self.registration.homography.matrix],
            },
        }


def _assume_starts(
    problem: Problem, contacts: dict[Hand, list[Contact]]
) -> tuple[dict[Hand, str | None], dict[Hand, list[Contact]], list[str]]:
    """Each hand's start hold and the contacts that count as moves.

    A hand normally shows up first on a start hold. When its first clear contact is somewhere
    else, its time on the start was missed (hands are often hidden by the body while sitting),
    so it is assumed to have started on the start hold the rules require.
    """
    starts = sorted(problem.starts, key=lambda hold: (hold.position.x, hold.position.y))
    required = {Hand.LEFT: starts[0].id, Hand.RIGHT: starts[-1].id}
    start_ids = {hold.id for hold in starts}
    first: dict[Hand, str | None] = {}
    moves: dict[Hand, list[Contact]] = {}
    notes = []
    for hand in _LIMB:
        seen = contacts[hand]
        if seen and seen[0].hold in start_ids:
            first[hand], moves[hand] = seen[0].hold, seen[1:]
        elif seen:
            first[hand], moves[hand] = required[hand], seen
            notes.append(f"{hand.value} hand assumed to start on {required[hand]}")
        else:
            first[hand], moves[hand] = None, []
    return first, moves, notes


def read_track(
    track: PoseTrack,
    problem: Problem,
    homography: Homography,
    settings: UsageSettings | None = None,
) -> tuple[ExtractedBeta, dict[Hand, list[Contact]], dict[Hand, float], list[str]]:
    """Project the hand tracks onto the wall and read off the holds each hand stopped on."""
    holds = {hold.id: hold.position for hold in problem.holds if hold.role is not Role.FOOT}
    finishes = frozenset(hold.id for hold in problem.finishes)
    contacts: dict[Hand, list[Contact]] = {}
    visible: dict[Hand, float] = {}
    for hand, limb in _LIMB.items():
        samples = [
            (time_s, None if point is None else homography.apply(point))
            for time_s, point in track.samples(limb)
        ]
        seen = sum(point is not None for _, point in samples)
        visible[hand] = seen / len(samples) if samples else 0.0
        contacts[hand] = detect_contacts(samples, holds, settings, quick=finishes)
    first, moves, notes = _assume_starts(problem, contacts)
    timed = sorted(
        (contact.start_s, order, Move(hand, contact.hold))
        for order, hand in enumerate(_LIMB)
        for contact in moves[hand]
    )
    beta = ExtractedBeta(first[Hand.LEFT], first[Hand.RIGHT], tuple(m for _, _, m in timed))
    return beta, contacts, visible, notes


def assess(problem: Problem, beta: ExtractedBeta, visible: dict[Hand, float]) -> list[str]:
    """Reasons not to trust this extraction. An empty list means it reads as a full ascent."""
    issues = []
    starts = {hold.id for hold in problem.starts}
    finishes = {hold.id for hold in problem.finishes}
    for hand, start in ((Hand.LEFT, beta.left_start), (Hand.RIGHT, beta.right_start)):
        if visible.get(hand, 0.0) < MIN_VISIBLE:
            issues.append(f"{hand.value} hand tracked in under {MIN_VISIBLE:.0%} of frames")
        if start is None:
            issues.append(f"{hand.value} hand never settled on a hold")
        elif start not in starts:
            issues.append(f"{hand.value} hand starts on {start}, which is not a start hold")
    reached = {move.hold for move in beta.moves} & finishes
    if len(finishes) == 2 and reached != finishes:
        issues.append("both finish holds were not reached")
    elif not reached:
        issues.append("no hand reached the finish hold")
    return issues


def extract_from_video(
    video: Path,
    problem: Problem,
    *,
    model_dir: Path,
    stride: int = 1,
    track_cache: Path | None = None,
    settings: UsageSettings | None = None,
) -> Extraction:
    """Locate the board from its LEDs, track the climber and read the beta."""
    registration = register_from_leds(detect_leds(median_frame(video)), problem)
    if track_cache is not None and track_cache.exists():
        track = PoseTrack.from_json(track_cache.read_text())
    else:
        track = track_video(video, ensure_model(model_dir), stride=stride)
        if track_cache is not None:
            track_cache.parent.mkdir(parents=True, exist_ok=True)
            track_cache.write_text(track.to_json())
    beta, contacts, visible, notes = read_track(track, problem, registration.homography, settings)
    issues = assess(problem, beta, visible)
    return Extraction(
        problem.name, beta, contacts, visible, registration, tuple(issues), tuple(notes)
    )


def save_extraction(
    extraction: Extraction, path: Path, extra: dict[str, Any] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**(extra or {}), **extraction.to_dict()}, indent=1))
