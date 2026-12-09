import pickle

import pytest

from flashbeta.beta import Hand, Move
from flashbeta.climber import Climber
from flashbeta.costs import CostWeights, move_cost
from flashbeta.errors import InvalidProblem
from flashbeta.moonboard2016 import (
    Catalogue,
    catalogue_from_scrape,
    find,
    load_betamove_predictions,
    load_hold_scores,
    load_scrape,
    slug,
    to_problem,
)
from flashbeta.problem import Role

RAW = {
    "101": {
        "url": "https://moonboard.com/Problems/View/101/an-easy-problem",
        "start": [[5, 4]],
        "mid": [[4, 7], [7, 9]],
        "end": [[6, 17]],
        "grade": "6B+",
        "is_benchmark": True,
        "repeats": 9000,
        "setter": {"Firstname": "Someone", "City": "Somewhere"},
    },
    "102": {
        "url": "https://moonboard.com/Problems/View/102/an-easy-problem",
        "start": [[0, 3]],
        "mid": [],
        "end": [[1, 17]],
        "grade": "6A",
        "is_benchmark": False,
        "repeats": 3,
    },
}


def test_scrape_becomes_catalogue_records_without_setter_details():
    catalogue = catalogue_from_scrape(RAW)
    first = catalogue[0]
    assert first["holds"] == [
        {"id": "F5", "role": "start"},
        {"id": "E8", "role": "hand"},
        {"id": "H10", "role": "hand"},
        {"id": "G18", "role": "finish"},
    ]
    assert (first["slug"], first["grade"], first["benchmark"]) == ("an-easy-problem", "6B+", True)
    assert "setter" not in first


def test_find_prefers_the_benchmark_and_ignores_punctuation_and_case():
    catalogue = catalogue_from_scrape(RAW)
    assert find(catalogue, "An Easy Problem!")["id"] == "101"
    assert find(catalogue, "no such problem") is None


def test_slug_handles_accents_and_apostrophes():
    assert slug("MAGGIE’S PROBLEM") == "maggie-s-problem"
    assert slug("fors%C3%B8k-17") == slug("forsøk 17")


def test_load_scrape_reads_plain_data(tmp_path):
    path = tmp_path / "scrape"
    path.write_bytes(pickle.dumps(RAW))
    assert load_scrape(path)["101"]["grade"] == "6B+"


def test_load_scrape_refuses_a_file_that_would_run_code(tmp_path):
    path = tmp_path / "scrape"
    path.write_bytes(pickle.dumps({"oops": pytest.raises}))
    with pytest.raises(InvalidProblem, match="plain data"):
        load_scrape(path)


def test_hold_scores_become_per_hand_difficulty(tmp_path):
    left, right = tmp_path / "left.csv", tmp_path / "right.csv"
    left.write_text("﻿X_coord,Y_coord,Difficulties,,\n4,7,9,,\n7,9,0,,\n")
    right.write_text("﻿X_coord,Y_coord,Difficulties,,\n4,7,3,,\n7,9,9,,\n")
    scores = load_hold_scores(left, right)
    assert scores["E8"] == (0.0, pytest.approx(2 / 3))
    assert scores["H10"] == (1.0, 0.0)


def test_a_hold_that_suits_one_hand_costs_less_for_that_hand():
    catalogue = catalogue_from_scrape(RAW)
    problem = to_problem(catalogue[0], {"E8": (0.0, 0.8)})
    start, target = problem.holds[0], problem.holds[1]
    assert target.role is Role.HAND
    args = (start, target, start, Climber(175), problem.angle_deg, CostWeights())
    assert move_cost(Hand.LEFT, *args) < move_cost(Hand.RIGHT, *args)


def test_problems_without_scores_default_to_easy_holds():
    problem = to_problem(catalogue_from_scrape(RAW)[0])
    assert all(hold.difficulty == 0.0 for hold in problem.holds)
    assert problem.angle_deg == 40.0


def test_catalogue_round_trips_through_a_folder(tmp_path):
    Catalogue(catalogue_from_scrape(RAW), {"E8": (0.0, 0.8)}).save(tmp_path / "cat")
    problem = Catalogue.load(tmp_path / "cat").problem("an easy problem")
    assert [hold.id for hold in problem.holds] == ["F5", "E8", "H10", "G18"]
    assert problem.holds[1].difficulty_right == 0.8


def test_catalogue_explains_a_missing_folder_and_a_missing_problem(tmp_path):
    with pytest.raises(InvalidProblem, match="import"):
        Catalogue.load(tmp_path / "nowhere")
    Catalogue(catalogue_from_scrape(RAW), {}).save(tmp_path / "cat")
    with pytest.raises(InvalidProblem, match="spelling"):
        Catalogue.load(tmp_path / "cat").problem("not a problem")


def test_betamove_tokens_become_moves_after_each_hands_start(tmp_path):
    path = tmp_path / "predictions"
    path.write_bytes(pickle.dumps({"101": ["F5-LH", "F5-RH", "E8-LH", "H10-RH", "G18-LH"]}))
    predictions = load_betamove_predictions(path)
    assert predictions["101"] == (
        Move(Hand.LEFT, "E8"),
        Move(Hand.RIGHT, "H10"),
        Move(Hand.LEFT, "G18"),
    )
