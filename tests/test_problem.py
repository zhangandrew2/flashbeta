import json

import pytest

from flashbeta.board import Point
from flashbeta.errors import InvalidProblem
from flashbeta.problem import Role, load_problem, problem_from_dict


def moonboard(holds, **extra):
    return {"name": "test", "board": "moonboard", "angle_deg": 40, "holds": holds, **extra}


def test_moonboard_holds_get_positions_from_their_ids():
    problem = problem_from_dict(
        moonboard(
            [
                {"id": "F5", "role": "start"},
                {"id": "f9"},
                {"id": "F13", "role": "finish"},
            ]
        )
    )
    assert [hold.id for hold in problem.holds] == ["F5", "F9", "F13"]
    assert problem.holds[1].position == Point(100.0, 162.0)
    assert problem.holds[1].role is Role.HAND
    assert problem.angle_deg == 40


def test_custom_board_takes_explicit_coordinates():
    problem = problem_from_dict(
        {
            "name": "gym",
            "holds": [
                {"id": "a", "role": "start", "x_cm": 10, "y_cm": 120},
                {"id": "b", "role": "finish", "x_cm": 40, "y_cm": 210, "difficulty": 0.5},
            ],
        }
    )
    assert problem.board == "custom"
    assert problem.holds[1].position == Point(40.0, 210.0)
    assert problem.holds[1].difficulty == 0.5


def test_custom_board_hold_without_coordinates_is_rejected():
    with pytest.raises(InvalidProblem, match="x_cm"):
        problem_from_dict({"name": "gym", "holds": [{"id": "a", "role": "start"}]})


@pytest.mark.parametrize(
    "holds, message",
    [
        ([{"id": "F13", "role": "finish"}], "start"),
        ([{"id": "F5", "role": "start"}], "finish"),
        (
            [
                {"id": "A5", "role": "start"},
                {"id": "B5", "role": "start"},
                {"id": "C5", "role": "start"},
                {"id": "F13", "role": "finish"},
            ],
            "start",
        ),
        (
            [
                {"id": "F5", "role": "start"},
                {"id": "F5"},
                {"id": "F13", "role": "finish"},
            ],
            "twice",
        ),
        ([{"id": "F5", "role": "toe"}, {"id": "F13", "role": "finish"}], "role"),
        (
            [{"id": "F5", "role": "start", "difficulty": 1.5}, {"id": "F13", "role": "finish"}],
            "difficulty",
        ),
    ],
)
def test_malformed_problems_are_rejected_with_a_reason(holds, message):
    with pytest.raises(InvalidProblem, match=message):
        problem_from_dict(moonboard(holds))


def test_load_problem_reads_json(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(
        json.dumps(moonboard([{"id": "F5", "role": "start"}, {"id": "F13", "role": "finish"}]))
    )
    assert load_problem(path).name == "test"


def test_load_problem_explains_broken_json(tmp_path):
    path = tmp_path / "p.json"
    path.write_text("{not json")
    with pytest.raises(InvalidProblem, match="not valid JSON"):
        load_problem(path)


def test_moonboard_problems_have_a_kickboard_and_custom_walls_do_not():
    holds = [{"id": "F5", "role": "start"}, {"id": "F13", "role": "finish"}]
    assert problem_from_dict(moonboard(holds)).kickboard_y_cm == -17.0
    assert problem_from_dict(moonboard(holds, kickboard_y_cm=None)).kickboard_y_cm is None
    custom = {"holds": [{**hold, "x_cm": 0, "y_cm": i * 100} for i, hold in enumerate(holds)]}
    assert problem_from_dict(custom).kickboard_y_cm is None
    assert problem_from_dict({**custom, "kickboard_y_cm": 15}).kickboard_y_cm == 15.0
