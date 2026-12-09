"""Find the cheapest hand sequence up a problem for one climber.

The search is exact: uniform-cost search over (left hold, right hold, holds used so far),
so the returned beta is optimal under the cost model. A beta that looks wrong is therefore
a fault in the cost model or the body model, never in the search.

This first version moves hands only. Feet, body position and momentum are not modelled.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass

from flashbeta.beta import Beta, Hand, Move
from flashbeta.climber import Climber
from flashbeta.errors import NoBetaFound
from flashbeta.problem import Hold, Problem, Role

State = tuple[int, int, int]  # left hold index, right hold index, bitmask of holds used
_GOAL: State = (-1, -1, -1)


@dataclass(frozen=True)
class CostWeights:
    """Relative weight of each term in a move's cost. Uncalibrated starting values."""

    reach: float = 1.0  # how stretched the hands end up, squared
    travel: float = (
        0.5  # how far the moving hand goes, squared: one long move costs more than two short ones
    )
    cross: float = 2.0  # how far the moving hand ends up past the other hand
    down: float = 1.0  # how far the moving hand goes down the wall
    hold: float = 1.0  # how poor the target hold is
    match: float = 0.3  # flat cost of bringing both hands onto one hold
    skip: float = 3.0  # leaving a marked hand hold unused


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
    """Cost of moving `hand` from `origin` to `target` while the other hand stays on `other`.

    Returns None when the two hands would end up further apart than the climber can span.
    """
    limit = climber.max_hand_distance_cm
    stretch = target.position.distance_to(other.position)
    if stretch > limit:
        return None
    travel = origin.position.distance_to(target.position)
    side = 1.0 if hand is Hand.LEFT else -1.0
    crossed = max(0.0, side * (target.position.x - other.position.x))
    down = max(0.0, origin.position.y - target.position.y)
    strength = weights.reach * (stretch / limit) ** 2 + weights.hold * target.difficulty
    movement = (
        weights.travel * (travel / limit) ** 2
        + (weights.cross * crossed + weights.down * down) / limit
    )
    match = weights.match if target.id == other.id else 0.0
    return steepness(angle_deg) * strength + movement + match


def _start_state(problem: Problem) -> State:
    """Left hand on the leftmost start hold, right hand on the other (or both on the only one)."""
    index = {hold.id: i for i, hold in enumerate(problem.holds)}
    starts = sorted(problem.starts, key=lambda hold: (hold.position.x, hold.position.y))
    left, right = index[starts[0].id], index[starts[-1].id]
    return left, right, (1 << left) | (1 << right)


def _is_finished(state: State, finishes: frozenset[int]) -> bool:
    hands = {state[0], state[1]}
    return hands == finishes if len(finishes) == 2 else bool(hands & finishes)


def _neighbours(
    state: State, problem: Problem, climber: Climber, weights: CostWeights
) -> Iterator[tuple[float, State, Move]]:
    """Every single-hand move available from `state`, with its cost."""
    left, right, used = state
    holds = problem.holds
    for hand in (Hand.LEFT, Hand.RIGHT):
        origin, other = (left, right) if hand is Hand.LEFT else (right, left)
        for j, target in enumerate(holds):
            if j == origin:
                continue
            # A used hold can be revisited only to match the other hand on it.
            if used >> j & 1 and j != other:
                continue
            step = move_cost(
                hand, holds[origin], target, holds[other], climber, problem.angle_deg, weights
            )
            if step is None:
                continue
            new_left, new_right = (j, right) if hand is Hand.LEFT else (left, j)
            yield step, (new_left, new_right, used | (1 << j)), Move(hand, target.id)


def _skipped(problem: Problem, used: int) -> tuple[str, ...]:
    return tuple(
        hold.id
        for i, hold in enumerate(problem.holds)
        if hold.role is Role.HAND and not used >> i & 1
    )


def _build_beta(
    problem: Problem, start: State, parents: dict[State, tuple[State, Move | None]], cost: float
) -> Beta:
    moves: list[Move] = []
    state, _ = parents[_GOAL]
    final = state
    while state != start:
        state, move = parents[state]
        if move is not None:
            moves.append(move)
    return Beta(
        left_start=problem.holds[start[0]].id,
        right_start=problem.holds[start[1]].id,
        moves=tuple(reversed(moves)),
        cost=cost,
        skipped=_skipped(problem, final[2]),
    )


def solve(
    problem: Problem,
    climber: Climber,
    weights: CostWeights | None = None,
    max_expansions: int = 2_000_000,
) -> Beta:
    """Return the cheapest hand sequence, or raise NoBetaFound if the climber cannot span it."""
    weights = weights or CostWeights()
    start = _start_state(problem)
    finishes = frozenset(i for i, hold in enumerate(problem.holds) if hold.role is Role.FINISH)
    best: dict[State, float] = {start: 0.0}
    parents: dict[State, tuple[State, Move | None]] = {}
    tiebreak = itertools.count()
    frontier: list[tuple[float, int, State]] = [(0.0, next(tiebreak), start)]

    def offer(cost: float, state: State, parent: State, move: Move | None) -> None:
        if cost < best.get(state, math.inf):
            best[state] = cost
            parents[state] = (parent, move)
            heapq.heappush(frontier, (cost, next(tiebreak), state))

    expansions = 0
    while frontier:
        cost, _, state = heapq.heappop(frontier)
        if cost > best[state]:
            continue
        if state == _GOAL:
            return _build_beta(problem, start, parents, cost)
        expansions += 1
        if expansions > max_expansions:
            raise NoBetaFound(
                f"This problem has too many holds to search exhaustively ({len(problem.holds)}). "
                "Remove holds that are not part of the route and try again."
            )
        if _is_finished(state, finishes):
            unused = len(_skipped(problem, state[2]))
            offer(cost + weights.skip * unused, _GOAL, state, None)
            continue
        for step, neighbour, move in _neighbours(state, problem, climber, weights):
            offer(cost + step, neighbour, state, move)

    raise NoBetaFound(
        "No sequence found: at least one move is longer than this climber can span "
        f"({climber.max_hand_distance_cm:.0f} cm between hands). "
        "Try a larger span, or check the hold positions."
    )
