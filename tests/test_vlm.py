import json

import pytest

from flashbeta.beta import Hand, Move
from flashbeta.climber import Climber
from flashbeta.errors import FlashbetaError
from flashbeta.evaluate import Case
from flashbeta.moonboard2016 import Catalogue, recorded_cases
from flashbeta.problem import problem_from_dict
from flashbeta.vlm import bench
from flashbeta.vlm.task import Reply, build_prompt, parse_answer, price, reading

PROBLEM = problem_from_dict(
    {
        "name": "test",
        "board": "moonboard",
        "angle_deg": 40,
        "holds": [
            {"id": "D5", "role": "start"},
            {"id": "G9"},
            {"id": "E11"},
            {"id": "F13", "role": "finish"},
        ],
    }
)
TRUTH = (Move(Hand.RIGHT, "G9"), Move(Hand.LEFT, "E11"), Move(Hand.RIGHT, "F13"))


def answer_text(moves=TRUTH, lit=("D5", "G9", "E11", "F13")):
    return json.dumps(
        {
            "lit_holds": [{"hold": hold, "role": "hand"} for hold in lit],
            "left_start": "D5",
            "right_start": "D5",
            "moves": [{"hand": move.hand.value, "hold": move.hold} for move in moves],
        }
    )


def test_the_question_gives_the_climber_and_lists_holds_only_when_asked():
    climber = Climber(height_cm=166, span_cm=170)
    plain = build_prompt(PROBLEM, climber)
    assert "166 cm tall" in plain
    assert "170 cm arm span" in plain
    assert "40 degrees" in plain
    assert "D5" not in plain
    listed = build_prompt(PROBLEM, climber, give_holds=True)
    assert "The lit holds are: start D5; hand G9, E11; finish F13." in listed


def test_reads_an_answer_and_how_well_the_lit_holds_were_seen():
    answer = parse_answer(answer_text(lit=("d5", "G9", "B2")))
    assert answer.moves == TRUTH
    assert (answer.left_start, answer.right_start) == ("D5", "D5")
    assert reading(PROBLEM, answer) == (2, 2, 1)


@pytest.mark.parametrize(
    "text", ["", "not json", '{"moves": []}', answer_text().replace('"L"', '"X"')]
)
def test_an_answer_not_in_the_asked_shape_is_no_answer(text):
    assert parse_answer(text) is None


def test_prices_known_models_and_refuses_unknown_ones():
    assert price("claude-opus-5-5", 1_000_000, 100_000) == pytest.approx(6.0)
    assert Reply("", 2_000, 500, "gpt-6.2-sol").cost("gpt-6.2-sol") == pytest.approx(0.009)
    with pytest.raises(FlashbetaError, match="No price"):
        price("some-new-model", 1, 1)


def cases(count):
    return [Case("k", PROBLEM, TRUTH, f"video{n}") for n in range(count)]


def test_run_scores_answers_saves_them_and_reuses_them(tmp_path):
    asked = []

    def ask(case):
        asked.append(case.source)
        return Reply(answer_text(), 1000, 200, "claude-opus-5-5")

    first = bench.run(cases(3), ask, "claude-opus-5-5", tmp_path, budget=5.0)
    assert [o.score.exact for o in first] == [True, True, True]
    assert len(asked) == 3
    again = bench.run(cases(3), ask, "claude-opus-5-5", tmp_path, budget=5.0)
    assert len(asked) == 3  # nothing asked twice
    assert all(o.cached for o in again)


def test_run_stops_before_the_average_answer_would_pass_the_budget(tmp_path):
    lines = []

    def ask(case):
        return Reply(answer_text(), 100_000, 10_000, "claude-opus-5-5")  # $0.60 each

    outcomes = bench.run(
        cases(5), ask, "claude-opus-5-5", tmp_path, budget=1.5, report=lines.append
    )
    assert len(outcomes) == 2
    assert "Stopped at the $1.50 budget, with $1.20 spent." in lines


def test_unusable_replies_are_counted_but_not_scored(tmp_path):
    replies = iter(
        [
            Reply("", 1000, 0, "claude-opus-5-5", stop="refusal"),
            Reply(answer_text(), 1000, 200, "claude-opus-4-8", stop="fallback"),
            Reply("garbled", 1000, 200, "claude-opus-5-5"),
            Reply(answer_text(moves=TRUTH[:2]), 1000, 200, "claude-opus-5-5"),
        ]
    )
    outcomes = bench.run(cases(4), lambda case: next(replies), "claude-opus-5-5", tmp_path, 5.0)
    assert [o.score is not None for o in outcomes] == [False, False, False, True]
    lines = bench.summarise(outcomes, "claude-opus-5-5", lambda case: TRUTH, "solver, fitted")
    assert lines[1].split()[1] == "1/4"
    assert lines[2].split()[2] == "4/4"
    assert "Unusable answers: 2 (fallback, refusal)." in lines
    assert lines[-1].startswith("Cost of all 4 answers: $0.03")


def test_held_out_codes_become_moves():
    assert bench.moves_from_codes(["RJ7", "LG10"]) == (
        Move(Hand.RIGHT, "J7"),
        Move(Hand.LEFT, "G10"),
    )


def test_cases_come_from_complete_extractions_only(tmp_path):
    record = {
        "id": "1",
        "slug": "test",
        "name": "test",
        "repeats": 0,
        "grade": "6B+",
        "benchmark": True,
        "holds": [
            {"id": "D5", "role": "start"},
            {"id": "G9", "role": "hand"},
            {"id": "F13", "role": "finish"},
        ],
    }
    Catalogue([record], {}).save(tmp_path / "catalogue")
    folder = tmp_path / "extractions"
    folder.mkdir()
    moves = [{"hand": "R", "hold": "G9"}, {"hand": "L", "hold": "F13"}]
    (folder / "a.json").write_text(
        json.dumps({"catalogue_id": "1", "complete": True, "moves": moves})
    )
    (folder / "b.json").write_text(
        json.dumps({"catalogue_id": "1", "complete": False, "moves": []})
    )
    found = recorded_cases(folder, tmp_path / "catalogue")
    assert [case.source for case in found] == ["a"]
    assert found[0].truth == (Move(Hand.RIGHT, "G9"), Move(Hand.LEFT, "F13"))
