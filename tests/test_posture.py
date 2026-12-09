import pytest

from flashbeta.board import Point
from flashbeta.climber import Climber
from flashbeta.posture import KICKBOARD, best_foothold, posture_cost
from flashbeta.problem import problem_from_dict

CLIMBER = Climber(height_cm=175)


def test_a_foot_a_comfortable_distance_below_the_hands_costs_nothing():
    hands = Point(100, 160)
    assert posture_cost(CLIMBER, hands, hands, Point(100, 20)) == 0.0


def test_a_stretched_body_costs_more_the_closer_it_gets_to_full_extension():
    hands = Point(100, 220)
    slightly = posture_cost(CLIMBER, hands, hands, Point(100, 40))
    nearly = posture_cost(CLIMBER, hands, hands, Point(100, 10))
    assert 0.0 < slightly < nearly


def test_a_foothold_too_far_below_the_hands_cannot_be_used():
    hands = Point(100, 240)
    assert posture_cost(CLIMBER, hands, hands, Point(100, 0)) is None


def test_a_foothold_level_with_the_hands_cannot_be_used():
    hands = Point(100, 160)
    assert posture_cost(CLIMBER, hands, hands, Point(100, 150)) is None


def test_a_foothold_far_out_to_the_side_cannot_be_used():
    hands = Point(100, 160)
    assert posture_cost(CLIMBER, hands, hands, Point(260, 20)) is None


def test_a_scrunched_body_costs_something():
    hands = Point(100, 160)
    assert posture_cost(CLIMBER, hands, hands, Point(100, 110)) > 0.0


def test_a_taller_climber_keeps_a_low_foothold_for_longer():
    hands = Point(100, 200)
    foot = Point(100, -20)
    assert posture_cost(Climber(height_cm=165), hands, hands, foot) is None
    assert posture_cost(Climber(height_cm=185), hands, hands, foot) is not None


def test_best_foothold_prefers_the_comfortable_one_and_never_a_held_hold():
    problem = problem_from_dict(
        {
            "name": "feet",
            "board": "moonboard",
            "angle_deg": 40,
            "holds": [
                {"id": "F5", "role": "start"},
                {"id": "F9"},
                {"id": "F3", "role": "foot"},
                {"id": "F13", "role": "finish"},
            ],
        }
    )
    by_id = {hold.id: hold for hold in problem.holds}
    cost, foothold = best_foothold(problem, CLIMBER, by_id["F9"], by_id["F13"])
    assert foothold == "F5"
    assert cost == pytest.approx(0.0)
    _, low = best_foothold(problem, CLIMBER, by_id["F5"], by_id["F9"])
    assert low in ("F3", KICKBOARD)


def test_no_foothold_in_range_returns_none():
    problem = problem_from_dict(
        {
            "name": "campus",
            "holds": [
                {"id": "s", "role": "start", "x_cm": 0, "y_cm": 200},
                {"id": "f", "role": "finish", "x_cm": 0, "y_cm": 300},
            ],
        }
    )
    start, finish = problem.holds
    assert best_foothold(problem, CLIMBER, start, finish) is None
