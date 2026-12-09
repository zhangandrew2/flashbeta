"""Find the cheapest hand sequence up a problem for one climber.

The search is exact: uniform-cost search over (left hold, right hold, holds used so far,
hand that moved last), so the returned beta is optimal under the cost model. A beta that
looks wrong is therefore a fault in the cost model or the body model, never in the search.

Hands are searched move by move. Feet are chosen per hand position (see posture.py).
Body position between holds and momentum are not modelled.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Iterator

from flashbeta.beta import Beta, Hand, Move
from flashbeta.climber import Climber
from flashbeta.costs import CostModel, CostWeights
from flashbeta.errors import NoBetaFound
from flashbeta.problem import Problem, Role

# Left hold index, right hold index, bitmask of holds used, hand that moved last.
State = tuple[int, int, int, Hand | None]
_GOAL: State = (-1, -1, -1, None)


def _start_state(problem: Problem) -> State:
    """Left hand on the leftmost start hold, right hand on the other (or both on the only one)."""
    index = {hold.id: i for i, hold in enumerate(problem.holds)}
    starts = sorted(problem.starts, key=lambda hold: (hold.position.x, hold.position.y))
    left, right = index[starts[0].id], index[starts[-1].id]
    return left, right, (1 << left) | (1 << right), None


def _is_finished(state: State, finishes: frozenset[int]) -> bool:
    hands = {state[0], state[1]}
    return hands == finishes if len(finishes) == 2 else bool(hands & finishes)


def _neighbours(state: State, model: CostModel) -> Iterator[tuple[float, State, Move]]:
    """Every single-hand move available from `state`, with its cost."""
    left, right, used, previous = state
    for hand in (Hand.LEFT, Hand.RIGHT):
        origin, other = (left, right) if hand is Hand.LEFT else (right, left)
        for j, target in enumerate(model.problem.holds):
            if j == origin or target.role is Role.FOOT:
                continue
            # A used hold can be revisited only to match the other hand on it.
            if used >> j & 1 and j != other:
                continue
            step = model.step(hand, origin, j, other, previous)
            if step is None:
                continue
            new_left, new_right = (j, right) if hand is Hand.LEFT else (left, j)
            yield step, (new_left, new_right, used | (1 << j), hand), Move(hand, target.id)


def _skipped(problem: Problem, used: int) -> tuple[str, ...]:
    return tuple(
        hold.id
        for i, hold in enumerate(problem.holds)
        if hold.role is Role.HAND and not used >> i & 1
    )


def _build_beta(
    model: CostModel, start: State, parents: dict[State, tuple[State, Move | None]], cost: float
) -> Beta:
    problem = model.problem
    moves: list[Move] = []
    feet: list[str | None] = []
    state, _ = parents[_GOAL]
    final = state
    while state != start:
        previous, move = parents[state]
        if move is not None:
            moves.append(move)
            feet.append(model.support(state[0], state[1]).foothold)
        state = previous
    return Beta(
        left_start=problem.holds[start[0]].id,
        right_start=problem.holds[start[1]].id,
        moves=tuple(reversed(moves)),
        cost=cost,
        skipped=_skipped(problem, final[2]),
        feet=tuple(reversed(feet)),
    )


def solve(
    problem: Problem,
    climber: Climber,
    weights: CostWeights | None = None,
    max_expansions: int = 2_000_000,
) -> Beta:
    """Return the cheapest hand sequence, or raise NoBetaFound if the climber cannot span it."""
    model = CostModel(problem, climber, weights)
    weights = model.weights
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
            return _build_beta(model, start, parents, cost)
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
        for step, neighbour, move in _neighbours(state, model):
            offer(cost + step, neighbour, state, move)

    raise NoBetaFound(
        "No sequence found: at least one move is longer than this climber can span "
        f"({climber.max_hand_distance_cm:.0f} cm between hands). "
        "Try a larger span, or check the hold positions."
    )
