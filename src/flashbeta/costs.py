"""What a move costs: hand geometry, hold quality, wall angle and foot support."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from flashbeta.beta import Hand
from flashbeta.climber import Climber
from flashbeta.errors import InvalidProblem
from flashbeta.posture import best_foothold
from flashbeta.problem import Hold, Problem


@dataclass(frozen=True)
class CostWeights:
    """Relative weight of each term in a move's cost.

    The defaults were fitted to 201 recorded ascents of MoonBoard 2016 benchmarks by one
    climber (166 cm tall, 166 cm span), read from video. On problems held out of the fit they
    score 0.870 similarity against 0.779 for the hand-picked values (HAND_PICKED). They
    describe that climber on that board, and are a starting point for anyone else.
    """

    reach: float = 1.0  # how stretched the hands end up, squared
    travel: float = 0.5  # how far the moving hand goes, squared: one long move costs more than two
    cross: float = 3.0  # how far the moving hand ends up past the other hand
    down: float = 1.0  # how far the moving hand goes down the wall
    hold: float = 1.5  # how poor the target hold is
    match: float = 0.34  # flat cost of bringing both hands onto one hold
    skip: float = 3.0  # leaving a marked hand hold unused
    feet: float = 0.75  # how awkward the best foothold is for the new hand position
    cut: float = 1.0  # no usable foothold: the feet come off the wall
    bump: float = 1.0  # moving the same hand twice in a row instead of alternating
    lead: float = 0.5  # how far the moving hand already is above the other one


# The values chosen by hand before any recorded ascent was seen, and the start of every fit.
# The defaults above were fitted on all 201 ascents, so a cross-validated fit that started from
# them would already know the problems it is scored on.
HAND_PICKED = CostWeights(
    reach=1.0,
    travel=0.5,
    cross=2.0,
    down=1.0,
    hold=1.0,
    match=0.3,
    skip=3.0,
    feet=1.0,
    cut=2.0,
    bump=0.0,
    lead=0.0,
)


def weights_from_dict(data: dict[str, float]) -> CostWeights:
    """Weights from a saved file. Names that are not weights are an error, not ignored."""
    known = {field.name for field in fields(CostWeights)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise InvalidProblem(
            f"Unknown weight '{unknown[0]}'. The weights are: {', '.join(sorted(known))}."
        )
    try:
        return CostWeights(**{name: float(value) for name, value in data.items()})
    except (TypeError, ValueError):
        raise InvalidProblem("Every weight must be a number.") from None


def steepness(angle_deg: float) -> float:
    """Multiplier on the strength-limited terms: 1 on a vertical wall or slab, up to 2 on a roof."""
    return 1.0 + math.sin(math.radians(min(max(angle_deg, 0.0), 90.0)))


def move_cost(  # noqa: PLR0913
    hand: Hand,
    origin: Hold,
    target: Hold,
    other: Hold,
    climber: Climber,
    angle_deg: float,
    weights: CostWeights,
) -> float | None:
    """Hand-geometry cost of moving `hand` from `origin` to `target` with the other on `other`.

    Returns None when the two hands would end up further apart than the climber can span.
    Foot support is added separately by CostModel.
    """
    limit = climber.max_hand_distance_cm
    stretch = target.position.distance_to(other.position)
    if stretch > limit:
        return None
    travel = origin.position.distance_to(target.position)
    side = 1.0 if hand is Hand.LEFT else -1.0
    crossed = max(0.0, side * (target.position.x - other.position.x))
    down = max(0.0, origin.position.y - target.position.y)
    lead = max(0.0, origin.position.y - other.position.y)
    poor = target.difficulty_for(hand is Hand.LEFT)
    strength = weights.reach * (stretch / limit) ** 2 + weights.hold * poor
    movement = (
        weights.travel * (travel / limit) ** 2
        + (weights.cross * crossed + weights.down * down + weights.lead * lead) / limit
    )
    match = weights.match if target.id == other.id else 0.0
    return steepness(angle_deg) * strength + movement + match


@dataclass(frozen=True)
class Support:
    """Foot support for one hand position: its cost and the foothold used (None = feet cut)."""

    cost: float
    foothold: str | None


class CostModel:
    """Costs for one problem and one climber, with foot support cached per hand position."""

    def __init__(self, problem: Problem, climber: Climber, weights: CostWeights | None = None):
        self.problem = problem
        self.climber = climber
        self.weights = weights or CostWeights()
        self._steep = steepness(problem.angle_deg)
        self._support: dict[tuple[int, int], Support] = {}

    def support(self, left: int, right: int) -> Support:
        """Foot support with the hands on holds `left` and `right` (indices into the problem)."""
        key = (left, right)
        if key not in self._support:
            holds = self.problem.holds
            found = best_foothold(self.problem, self.climber, holds[left], holds[right])
            cut = Support(self._steep * self.weights.cut, None)
            if found is None:
                self._support[key] = cut
            else:
                standing = Support(self._steep * self.weights.feet * found[0], found[1])
                self._support[key] = min(standing, cut, key=lambda support: support.cost)
        return self._support[key]

    def step(
        self, hand: Hand, origin: int, target: int, other: int, previous: Hand | None = None
    ) -> float | None:
        """Full cost of one move, or None when the hands cannot span it.

        `previous` is the hand that made the move before this one, if any.
        """
        holds = self.problem.holds
        hands = move_cost(
            hand,
            holds[origin],
            holds[target],
            holds[other],
            self.climber,
            self.problem.angle_deg,
            self.weights,
        )
        if hands is None:
            return None
        left, right = (target, other) if hand is Hand.LEFT else (other, target)
        repeat = self.weights.bump if previous is hand else 0.0
        return hands + self.support(left, right).cost + repeat
