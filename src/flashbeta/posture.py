"""Where the feet can be for a given pair of hand holds, and how awkward that is.

Feet are not searched as separate moves. For each hand position the model picks the single
best supporting foothold, which is enough to make height matter: a short climber runs out of
footholds sooner and has to cut loose.
"""

from __future__ import annotations

from flashbeta.board import Point
from flashbeta.climber import (
    COMFORTABLE_BODY_LENGTH_FRACTIONS,
    MAX_BODY_LENGTH_FRACTION,
    MAX_FOOT_SIDE_FRACTION,
    MIN_FOOT_GAP_FRACTION,
    Climber,
)
from flashbeta.problem import Hold, Problem

KICKBOARD = "kickboard"
_SIDE_WEIGHT = 0.5


def posture_cost(climber: Climber, low_hand: Point, high_hand: Point, foot: Point) -> float | None:
    """Awkwardness of standing on `foot` with the hands on these two points. None if impossible.

    Zero inside the comfortable band, rising to 1 at full stretch or fully scrunched, plus up to
    0.5 for a foothold out to the side.
    """
    height = climber.height_cm
    gap = low_hand.y - foot.y
    length = high_hand.y - foot.y
    side = abs(foot.x - (low_hand.x + high_hand.x) / 2)
    max_length = MAX_BODY_LENGTH_FRACTION * height
    max_side = MAX_FOOT_SIDE_FRACTION * height
    min_gap = MIN_FOOT_GAP_FRACTION * height
    if gap < min_gap or length > max_length or side > max_side:
        return None
    scrunched_below, stretched_above = (f * height for f in COMFORTABLE_BODY_LENGTH_FRACTIONS)
    stretch = max(0.0, length - stretched_above) / (max_length - stretched_above)
    scrunch = max(0.0, scrunched_below - length) / (scrunched_below - min_gap)
    return stretch**2 + scrunch**2 + _SIDE_WEIGHT * (side / max_side) ** 2


def _footholds(problem: Problem, left: Hold, right: Hold) -> list[tuple[str, Point]]:
    """Every place a foot may go: any hold on the problem not in a hand, plus the kickboard."""
    spots = [
        (hold.id, hold.position) for hold in problem.holds if hold.id not in (left.id, right.id)
    ]
    if problem.kickboard_y_cm is not None:
        under_hands = (left.position.x + right.position.x) / 2
        spots.append((KICKBOARD, Point(under_hands, problem.kickboard_y_cm)))
    return spots


def best_foothold(
    problem: Problem, climber: Climber, left: Hold, right: Hold
) -> tuple[float, str] | None:
    """The least awkward foothold for this hand position, or None if the feet have to cut loose."""
    low, high = sorted((left.position, right.position), key=lambda point: point.y)
    best: tuple[float, str] | None = None
    for name, spot in _footholds(problem, left, right):
        cost = posture_cost(climber, low, high, spot)
        if cost is not None and (best is None or cost < best[0]):
            best = (cost, name)
    return best
