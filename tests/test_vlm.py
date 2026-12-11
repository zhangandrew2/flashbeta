import json

import pytest

from flashbeta import cli
from flashbeta.beta import Hand, Move
from flashbeta.climber import Climber
from flashbeta.errors import FlashbetaError
from flashbeta.evaluate import Case
from flashbeta.moonboard2016 import Catalogue, recorded_cases
from flashbeta.problem import problem_from_dict
from flashbeta.vlm import bench
from flashbeta.vlm.task import build_prompt, parse_answer, reading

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
CLIMBER = Climber(height_cm=166, span_cm=170)


def answer_text(moves=TRUTH, lit=("D5", "G9", "E11", "F13")):
    return json.dumps(
        {
            "lit_holds": [{"hold": hold, "role": "hand"} for hold in lit],
            "left_start": "D5",
            "right_start": "D5",
            "moves": [{"hand": move.hand.value, "hold": move.hold} for move in moves],
        }
    )


def test_the_question_gives_the_climber_the_answer_shape_and_lists_holds_only_when_asked():
    plain = build_prompt(PROBLEM, CLIMBER)
    assert "166 cm tall" in plain
    assert "170 cm arm span" in plain
    assert "40 degrees" in plain
    assert '"lit_holds"' in plain  # the JSON shape is part of the question
    assert "The lit holds are" not in plain
    listed = build_prompt(PROBLEM, CLIMBER, give_holds=True)
    assert "The lit holds are: start D5; hand G9, E11; finish F13." in listed


def test_reads_an_answer_and_how_well_the_lit_holds_were_seen():
    answer = parse_answer(answer_text(lit=("d5", "G9", "B2")))
    assert answer.moves == TRUTH
    assert (answer.left_start, answer.right_start) == ("D5", "D5")
    assert reading(PROBLEM, answer) == (2, 2, 1)


def test_text_around_the_json_is_ignored():
    fenced = f"Here is my answer:\n```json\n{answer_text()}\n```\n"
    assert parse_answer(fenced).moves == TRUTH


@pytest.mark.parametrize(
    "text", ["", "not json", "} {", '{"moves": []}', answer_text().replace('"L"', '"X"')]
)
def test_an_answer_not_in_the_asked_shape_is_no_answer(text):
    assert parse_answer(text) is None


def cases(count):
    return [Case("k", PROBLEM, TRUTH, f"video{n}") for n in range(count)]


def test_questions_are_written_once_and_saved_answers_are_scored(tmp_path):
    made = []

    def make_photo(case):
        made.append(case.source)
        return b"jpeg"

    assert bench.write_questions(cases(3), tmp_path, CLIMBER, False, make_photo) == 3
    assert bench.write_questions(cases(3), tmp_path, CLIMBER, False, make_photo) == 0
    assert made == ["video0", "video1", "video2"]
    assert (tmp_path / "questions" / "video0.jpg").read_bytes() == b"jpeg"
    assert "166 cm tall" in (tmp_path / "questions" / "video0.txt").read_text()

    (tmp_path / "video0.json").write_text(answer_text())
    (tmp_path / "video1.json").write_text("I can't tell from this photo.")
    outcomes = bench.load_answers(cases(3), tmp_path)
    assert [o.case.source for o in outcomes] == ["video0", "video1"]  # video2 not answered yet
    assert outcomes[0].score.exact
    assert outcomes[1].answer is None
    assert outcomes[1].score is None


def test_an_answer_is_never_scored_against_a_question_it_was_not_asked(tmp_path):
    def make_photo(case):
        return b"jpeg"

    bench.write_questions(cases(1), tmp_path, CLIMBER, False, make_photo)
    # Unanswered, the question is simply rewritten for the new settings.
    assert bench.write_questions(cases(1), tmp_path, CLIMBER, True, make_photo) == 1
    (tmp_path / "video0.json").write_text(answer_text())
    with pytest.raises(FlashbetaError, match="different question"):
        bench.write_questions(cases(1), tmp_path, CLIMBER, False, make_photo)


def test_summary_puts_the_model_beside_the_solver_on_the_answered_problems(tmp_path):
    bench.write_questions(cases(4), tmp_path, CLIMBER, False, lambda case: b"jpeg")
    (tmp_path / "video0.json").write_text(answer_text())
    (tmp_path / "video1.json").write_text("garbled")
    (tmp_path / "video2.json").write_text(answer_text(moves=TRUTH[:2]))
    outcomes = bench.load_answers(cases(4), tmp_path)
    lines = bench.summarise(outcomes, "some-model", lambda case: TRUTH, "solver, fitted")
    assert lines[1].split()[:2] == ["some-model", "2/3"]
    assert lines[2].split()[2] == "3/3"
    assert "Unusable answers: 1 (not the JSON asked for)." in lines


def test_held_out_codes_become_moves():
    assert bench.moves_from_codes(["RJ7", "LG10"]) == (
        Move(Hand.RIGHT, "J7"),
        Move(Hand.LEFT, "G10"),
    )


def write_recorded_ascent(tmp_path):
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
    return folder, moves


def test_cases_come_from_complete_extractions_only(tmp_path):
    folder, _ = write_recorded_ascent(tmp_path)
    found = recorded_cases(folder, tmp_path / "catalogue")
    assert [case.source for case in found] == ["a"]
    assert found[0].truth == (Move(Hand.RIGHT, "G9"), Move(Hand.LEFT, "F13"))


def test_the_command_writes_the_questions_then_scores_the_answers(tmp_path, monkeypatch, capsys):
    folder, moves = write_recorded_ascent(tmp_path)
    monkeypatch.setattr(bench, "photo", lambda video, frames: b"jpeg")
    answers = tmp_path / "some-model-photo"
    argv = [
        "vision-baseline",
        str(folder),
        "--catalogue",
        str(tmp_path / "catalogue"),
        "--videos",
        str(tmp_path / "videos"),
        "--answers",
        str(answers),
    ]
    assert cli.main(argv) == 0
    assert "0 of 1 problems answered" in capsys.readouterr().out
    assert (answers / "questions" / "a.jpg").exists()

    reply = {"lit_holds": [], "left_start": "D5", "right_start": "D5", "moves": moves}
    (answers / "a.json").write_text(json.dumps(reply))
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "1 of 1 problems answered" in out
    assert "some-model-photo, photo only:" in out
    assert "some-model-photo" in out.splitlines()[-4]
