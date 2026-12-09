import itertools

import pytest

from flashbeta.beta import Hand
from flashbeta.climber import Climber
from flashbeta.costs import CostModel, CostWeights, move_cost
from flashbeta.errors import NoBetaFound
from flashbeta.problem import Role, problem_from_dict
from flashbeta.solver import solve

L, R = Hand.LEFT, Hand.RIGHT
AVERAGE = Climber(height_cm=175, span_cm=175)


def moonboard(*holds, angle=40):
    """Build a MoonBoard problem from 'F5:start', 'F9', 'F13:finish' style specs."""
    parsed = []
    for spec in holds:
        hold_id, _, role = spec.partition(":")
        parsed.append({"id": hold_id, "role": role or "hand"})
    return problem_from_dict(
        {"name": "test", "board": "moonboard", "angle_deg": angle, "holds": parsed}
    )


def as_pairs(beta):
    return [(move.hand, move.hold) for move in beta.moves]


def test_two_start_holds_put_the_left_hand_on_the_left_hold():
    beta = solve(moonboard("H5:start", "D5:start", "F9", "F13:finish"), AVERAGE)
    assert (beta.left_start, beta.right_start) == ("D5", "H5")


def test_one_start_hold_takes_both_hands():
    beta = solve(moonboard("F5:start", "F9", "F13:finish"), AVERAGE)
    assert (beta.left_start, beta.right_start) == ("F5", "F5")


def test_beta_ends_on_the_finish_and_uses_every_hold():
    beta = solve(
        moonboard("D5:start", "G5:start", "F8", "C10", "G12", "E15", "F18:finish"), AVERAGE
    )
    assert beta.moves[-1].hold == "F18"
    assert sorted(move.hold for move in beta.moves) == sorted(["F8", "C10", "G12", "E15", "F18"])
    assert beta.skipped == ()


def test_hands_do_not_cross_when_they_do_not_have_to():
    beta = solve(moonboard("D5:start", "H5:start", "C9", "I9", "F13:finish"), AVERAGE)
    by_hold = {move.hold: move.hand for move in beta.moves}
    assert by_hold["C9"] is L
    assert by_hold["I9"] is R


def test_two_finish_holds_need_a_hand_each():
    beta = solve(moonboard("F5:start", "F9", "D13:finish", "H13:finish"), AVERAGE)
    final = {move.hand: move.hold for move in beta.moves}
    assert final == {L: "D13", R: "H13"}


def test_a_move_longer_than_the_climbers_span_has_no_beta():
    # F5 to F13 is 160 cm between hands with nothing in between.
    with pytest.raises(NoBetaFound, match="span"):
        solve(moonboard("F5:start", "F13:finish"), Climber(height_cm=160, span_cm=160))


def test_a_longer_span_makes_the_same_move_possible():
    beta = solve(moonboard("F5:start", "F13:finish"), Climber(height_cm=185, span_cm=185))
    assert [move.hold for move in beta.moves] == ["F13"]


def test_a_hold_out_of_reach_is_skipped_only_by_the_climber_who_cannot_reach_it():
    # A7 is 108 cm sideways from both F5 and F9.
    problem = moonboard("F5:start", "A7", "F9", "F13:finish")
    tall = solve(problem, Climber(height_cm=185, span_cm=185))
    short = solve(problem, Climber(height_cm=150, span_cm=115))
    assert "A7" in [move.hold for move in tall.moves]
    assert tall.skipped == ()
    assert short.skipped == ("A7",)
    assert short.moves[-1].hold == "F13"


def test_hands_match_when_that_beats_a_long_reach_from_below_or_a_cross():
    problem = problem_from_dict(
        {
            "name": "match",
            "holds": [
                {"id": "s", "role": "start", "x_cm": 100, "y_cm": 0},
                {"id": "m", "x_cm": 100, "y_cm": 140},
                {"id": "f", "role": "finish", "x_cm": 0, "y_cm": 240},
            ],
        }
    )
    beta = solve(problem, AVERAGE)
    # Both hands come up to "m" before the left hand goes out left to the finish.
    assert [move.hold for move in beta.moves] == ["m", "m", "f"]
    assert beta.moves[-1].hand is L


def test_matching_costs_the_match_weight_on_top_of_the_move():
    problem = moonboard("F5:start", "F9", "F13:finish")
    start, mid = problem.holds[0], problem.holds[1]
    free = CostWeights(match=0.0)
    paid = CostWeights(match=0.7)
    args = (L, start, mid, mid, AVERAGE, problem.angle_deg)
    assert move_cost(*args, paid) == pytest.approx(move_cost(*args, free) + 0.7)


def test_moving_the_hand_already_above_the_other_costs_the_lead_weight_per_cm_of_gap():
    problem = moonboard("D5:start", "G9", "E11:finish")
    low, high, target = problem.holds
    gap = high.position.y - low.position.y

    def cost(hand, origin, other, lead):
        weights = CostWeights(lead=lead)
        return move_cost(hand, origin, target, other, AVERAGE, problem.angle_deg, weights)

    extra = cost(R, high, low, 1.0) - cost(R, high, low, 0.0)
    assert extra == pytest.approx(gap / AVERAGE.max_hand_distance_cm)
    # Moving the lower hand up past the other costs nothing extra.
    assert cost(L, low, high, 1.0) == pytest.approx(cost(L, low, high, 0.0))


def test_solve_is_deterministic():
    problem = moonboard("D5:start", "G5:start", "F8", "C10", "G12", "E15", "F18:finish")
    assert solve(problem, AVERAGE) == solve(problem, AVERAGE)


def brute_force_cost(problem, climber, weights):
    """Cheapest total cost over every ordering of hand moves, by exhaustive enumeration."""
    model = CostModel(problem, climber, weights)
    index = {hold.id: i for i, hold in enumerate(problem.holds)}
    starts = sorted(problem.starts, key=lambda h: (h.position.x, h.position.y))
    finishes = {index[hold.id] for hold in problem.finishes}
    hands_only = [i for i, h in enumerate(problem.holds) if h.role is not Role.FOOT]
    optional = [i for i, h in enumerate(problem.holds) if h.role is Role.HAND]
    best = float("inf")

    def walk(left, right, used, cost, previous=None):
        nonlocal best
        done = {left, right} == finishes if len(finishes) == 2 else bool({left, right} & finishes)
        if done:
            skipped = sum(1 for i in optional if i not in used)
            best = min(best, cost + weights.skip * skipped)
            return
        for hand, target in itertools.product((L, R), hands_only):
            origin, other = (left, right) if hand is L else (right, left)
            if target == origin or (target in used and target != other):
                continue
            step = model.step(hand, origin, target, other, previous)
            if step is None:
                continue
            new_left, new_right = (target, right) if hand is L else (left, target)
            walk(new_left, new_right, used | {target}, cost + step, hand)

    first, last = index[starts[0].id], index[starts[-1].id]
    walk(first, last, {first, last}, 0.0)
    return best


@pytest.mark.parametrize(
    "specs",
    [
        ("D5:start", "G5:start", "F8", "C10", "G12", "F15:finish"),
        ("F5:start", "A7", "F9", "F13:finish"),
        ("E4:start", "H7", "D9", "G11", "D13:finish", "H13:finish"),
        ("F5:start", "C3:foot", "F9", "I7:foot", "F13:finish"),
    ],
)
@pytest.mark.parametrize("bump", [0.0, 0.8])
def test_solver_cost_matches_exhaustive_search(specs, bump):
    problem = moonboard(*specs)
    weights = CostWeights(bump=bump)
    beta = solve(problem, AVERAGE, weights)
    assert beta.cost == pytest.approx(brute_force_cost(problem, AVERAGE, weights))


def test_steeper_walls_cost_more_for_the_same_moves():
    specs = ("D5:start", "G5:start", "F8", "C10", "F13:finish")
    vertical = solve(moonboard(*specs, angle=0), AVERAGE)
    steep = solve(moonboard(*specs, angle=40), AVERAGE)
    assert steep.cost > vertical.cost


def custom(*holds):
    return problem_from_dict(
        {
            "name": "custom",
            "holds": [
                {"id": name, "role": role, "x_cm": x, "y_cm": y} for name, role, x, y in holds
            ],
        }
    )


def test_foot_only_holds_are_never_taken_by_a_hand_or_reported_as_skipped():
    beta = solve(moonboard("F5:start", "F7:foot", "F9", "F13:finish"), AVERAGE)
    assert "F7" not in [move.hold for move in beta.moves]
    assert beta.skipped == ()


def test_each_move_reports_the_foothold_that_supports_it():
    beta = solve(moonboard("F5:start", "F9", "F13:finish"), AVERAGE)
    assert len(beta.feet) == len(beta.moves)
    assert beta.feet[0] == "kickboard"
    assert beta.feet[-1] == "F5"


def test_a_short_climber_cuts_loose_where_a_tall_one_keeps_a_foot_on():
    # One long pull off a single low foothold: 230 cm from the foothold to the finish.
    problem = custom(("s", "start", 0, 150), ("toe", "foot", 0, 60), ("f", "finish", 0, 290))
    tall = solve(problem, Climber(height_cm=190, span_cm=175))
    short = solve(problem, Climber(height_cm=170, span_cm=175))
    assert tall.feet == ("toe",)
    assert short.feet == (None,)
    assert short.cost > tall.cost


def test_a_bump_penalty_makes_the_hands_alternate():
    # Three holds up the right-hand side: one hand can walk up them all, or the hands can swap.
    problem = moonboard("G4:start", "H7", "H10", "H13", "H16:finish")
    free = solve(problem, AVERAGE, CostWeights(bump=0.0, match=5.0))
    strict = solve(problem, AVERAGE, CostWeights(bump=3.0, match=5.0))

    def repeats(beta):
        return sum(a.hand is b.hand for a, b in zip(beta.moves, beta.moves[1:], strict=False))

    assert repeats(strict) <= repeats(free)
    assert repeats(strict) == 0
