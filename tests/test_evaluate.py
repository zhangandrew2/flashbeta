import json

import pytest

from flashbeta.beta import Hand, Move
from flashbeta.evaluate import Case, climb_moves, evaluate, load_cases, score
from flashbeta.problem import problem_from_dict

L, R = Hand.LEFT, Hand.RIGHT


def problem(*finishes):
    holds = [{"id": "F5", "role": "start"}, {"id": "E8"}, {"id": "H10"}]
    holds += [{"id": hold, "role": "finish"} for hold in finishes]
    return problem_from_dict({"name": "p", "board": "moonboard", "holds": holds})


ONE = problem("G13")
TWO = problem("D13", "H13")


def test_moves_after_the_first_touch_of_a_single_finish_are_dropped():
    moves = (Move(L, "E8"), Move(R, "G13"), Move(L, "G13"), Move(R, "H10"))
    assert climb_moves(ONE, moves) == (Move(L, "E8"), Move(R, "G13"))


def test_two_finish_holds_both_have_to_be_held():
    moves = (Move(L, "D13"), Move(R, "H10"), Move(R, "H13"), Move(L, "E8"))
    assert climb_moves(TWO, moves) == moves[:3]


def test_a_sequence_that_never_finishes_is_kept_whole():
    moves = (Move(L, "E8"), Move(R, "H10"))
    assert climb_moves(ONE, moves) == moves


def test_matching_the_finish_does_not_count_against_a_prediction():
    truth = (Move(L, "E8"), Move(R, "H10"), Move(L, "G13"), Move(R, "G13"))
    predicted = (Move(L, "E8"), Move(R, "H10"), Move(L, "G13"))
    result = score(ONE, predicted, truth)
    assert result.exact
    assert result.hands_and_holds == 1.0


def test_right_holds_with_the_wrong_hands_score_on_holds_only():
    truth = (Move(L, "E8"), Move(R, "G13"))
    predicted = (Move(R, "E8"), Move(L, "G13"))
    result = score(ONE, predicted, truth)
    assert (result.hands_and_holds, result.holds_only, result.exact) == (0.0, 1.0, False)


def test_evaluate_averages_answered_cases_and_counts_the_rest():
    good = Case("a", ONE, (Move(L, "E8"), Move(R, "G13")))
    hard = Case("b", ONE, (Move(L, "H10"), Move(R, "G13")))
    answers = {"a": good.truth, "b": None}
    summary, results = evaluate([good, hard], lambda case: answers[case.key])
    assert (summary.cases, summary.answered) == (2, 1)
    assert summary.hands_and_holds == 1.0
    assert summary.exact == 1.0
    assert results[1][1] is None


def test_evaluate_with_no_answers_reports_zeros():
    summary, _ = evaluate([Case("a", ONE, (Move(L, "G13"),))], lambda case: None)
    assert (summary.answered, summary.hands_and_holds) == (0, 0.0)


def test_load_cases_keeps_only_complete_extractions(tmp_path):
    base = {"problem": "p", "catalogue_id": "7", "moves": [{"hand": "L", "hold": "G13"}]}
    (tmp_path / "a.json").write_text(json.dumps({**base, "complete": True, "video_id": "vid"}))
    (tmp_path / "b.json").write_text(json.dumps({**base, "complete": False}))
    cases = load_cases(tmp_path, lambda data: ONE)
    assert [(case.key, case.source) for case in cases] == [("7", "vid")]
    assert cases[0].truth == (Move(L, "G13"),)
    assert load_cases(tmp_path, lambda data: None) == []


def test_summary_row_lines_up_under_the_header():
    summary, _ = evaluate([Case("a", ONE, (Move(L, "G13"),))], lambda case: case.truth)
    assert summary.row("solver").split()[1] == "1/1"
    assert pytest.approx(1.0) == float(summary.row("solver").split()[2])
