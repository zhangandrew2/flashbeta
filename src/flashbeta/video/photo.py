"""From a single photo of a lit MoonBoard to a beta drawn on that photo."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from flashbeta.beta import Beta, Hand
from flashbeta.board import Point
from flashbeta.errors import FlashbetaError
from flashbeta.moonboard2016 import to_problem
from flashbeta.problem import Problem, Role
from flashbeta.video.homography import Homography
from flashbeta.video.leds import Led
from flashbeta.video.register import Registration, RegistrationFailed, register_from_leds

_ROLE_BGR = {
    Role.START: (91, 157, 46),
    Role.HAND: (212, 111, 59),
    Role.FINISH: (69, 69, 214),
    Role.FOOT: (39, 162, 201),
}
_HAND_BGR = {Hand.LEFT: (228, 63, 123), Hand.RIGHT: (46, 87, 228)}


@dataclass(frozen=True)
class Identified:
    """A catalogue problem whose LEDs match what is lit in the photo."""

    record: Mapping[str, Any]
    problem: Problem
    registration: Registration

    @property
    def rank(self) -> tuple[float, float, float]:
        """Higher is better: share of LEDs matched, share of lights explained, tightness."""
        share = self.registration.matched / self.registration.expected
        return (share, self.registration.explained, -self.registration.error_cm)


def identify(
    leds: Sequence[Led],
    records: Iterable[Mapping[str, Any]],
    scores: Mapping[str, tuple[float, float]] | None = None,
) -> list[Identified]:
    """Every catalogue problem that the lit LEDs are consistent with, best first."""
    found = []
    for record in records:
        try:
            problem = to_problem(record, scores)
            registration = register_from_leds(leds, problem)
        except (RegistrationFailed, FlashbetaError):
            continue
        found.append(Identified(record, problem, registration))
    return sorted(found, key=lambda item: item.rank, reverse=True)


def draw_beta(image: Any, to_wall: Homography, problem: Problem, beta: Beta | None = None) -> Any:
    """A copy of the photo with the problem's holds ringed and the beta numbered on top."""
    import cv2  # noqa: PLC0415

    canvas = image.copy()
    to_pixels = to_wall.inverse()
    unit = max(canvas.shape[0], canvas.shape[1]) / 1000.0
    centre: dict[str, tuple[int, int]] = {}
    for hold in problem.holds:
        pixel = to_pixels.apply(hold.position)
        edge = to_pixels.apply(Point(hold.position.x + 9.0, hold.position.y))
        radius = max(int(pixel.distance_to(edge)), int(8 * unit))
        centre[hold.id] = (int(pixel.x), int(pixel.y))
        cv2.circle(canvas, centre[hold.id], radius, _ROLE_BGR[hold.role], max(2, int(3 * unit)))
    if beta is None:
        return canvas
    trail = {Hand.LEFT: [beta.left_start], Hand.RIGHT: [beta.right_start]}
    for move in beta.moves:
        trail[move.hand].append(move.hold)
    for hand, holds in trail.items():
        for a, b in zip(holds, holds[1:], strict=False):
            cv2.line(
                canvas, centre[a], centre[b], _HAND_BGR[hand], max(2, int(2 * unit)), cv2.LINE_AA
            )
    seen: dict[str, int] = {}
    for number, move in enumerate(beta.moves, start=1):
        x, y = centre[move.hold]
        nth = seen.get(move.hold, 0)
        seen[move.hold] = nth + 1
        side = 1 if move.hand is Hand.RIGHT else -1
        at = (int(x + side * 26 * unit), int(y + nth * 30 * unit))
        cv2.circle(canvas, at, int(13 * unit), _HAND_BGR[move.hand], -1, cv2.LINE_AA)
        label = str(number)
        scale = 0.6 * unit
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(
            canvas,
            label,
            (at[0] - width // 2, at[1] + height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            max(1, int(2 * unit)),
            cv2.LINE_AA,
        )
    return canvas
