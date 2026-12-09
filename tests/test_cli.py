import json
import pickle
from types import SimpleNamespace

import cv2
import numpy as np

from flashbeta.board import moonboard_led_position
from flashbeta.cli import _report_identification, main
from flashbeta.video.homography import Homography

PROBLEM = {
    "name": "cli-test",
    "board": "moonboard",
    "angle_deg": 40,
    "holds": [
        {"id": "D5", "role": "start"},
        {"id": "H5", "role": "start"},
        {"id": "B9"},
        {"id": "J9"},
        {"id": "F13", "role": "finish"},
    ],
}


def write(tmp_path, name, payload):
    path = tmp_path / name
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
    return str(path)


def test_solve_prints_numbered_moves(tmp_path, capsys):
    code = main(["solve", write(tmp_path, "p.json", PROBLEM), "--height", "175"])
    out = capsys.readouterr().out
    assert code == 0
    assert "cli-test" in out
    assert "start  L D5  R H5" in out
    assert " 1  " in out
    assert "feet: kickboard" in out
    assert "F13" in out


def test_solve_scores_against_a_truth_file(tmp_path, capsys):
    problem = write(tmp_path, "p.json", PROBLEM)
    assert main(["solve", problem, "--height", "175"]) == 0
    first = capsys.readouterr().out
    predicted = [
        {"hand": line.split()[1], "hold": line.split()[2]}
        for line in first.splitlines()
        if line[:3].strip().isdigit()
    ]
    truth = write(tmp_path, "truth.json", {"moves": predicted})
    assert main(["solve", problem, "--height", "175", "--truth", truth]) == 0
    assert "similarity to truth: 1.00" in capsys.readouterr().out


def test_missing_file_gets_a_plain_message_and_no_traceback(tmp_path, capsys):
    code = main(["solve", str(tmp_path / "nope.json"), "--height", "175"])
    err = capsys.readouterr().err
    assert code == 2
    assert "could not read" in err.lower()
    assert "Traceback" not in err


def test_unreachable_problem_gets_a_plain_message(tmp_path, capsys):
    problem = {**PROBLEM, "holds": [{"id": "F5", "role": "start"}, {"id": "F13", "role": "finish"}]}
    code = main(["solve", write(tmp_path, "p.json", problem), "--height", "150"])
    err = capsys.readouterr().err
    assert code == 2
    assert "span" in err


def test_broken_json_gets_a_plain_message(tmp_path, capsys):
    code = main(["solve", write(tmp_path, "p.json", "{oops"), "--height", "175"])
    assert code == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_svg_option_writes_a_diagram(tmp_path, capsys):
    out = tmp_path / "beta.svg"
    code = main(["solve", write(tmp_path, "p.json", PROBLEM), "--height", "175", "--svg", str(out)])
    assert code == 0
    assert out.read_text().startswith("<svg")
    assert "diagram:" in capsys.readouterr().out


def test_import_then_solve_by_name(tmp_path, capsys):
    raw = {
        "1": {
            "url": "https://moonboard.com/Problems/View/1/cli-catalogue-problem",
            "start": [[3, 4], [7, 4]],
            "mid": [[2, 8], [8, 8]],
            "end": [[5, 12]],
            "grade": "6B+",
            "is_benchmark": True,
            "repeats": 10,
        }
    }
    scrape = tmp_path / "scrape"
    scrape.write_bytes(pickle.dumps(raw))
    catalogue = str(tmp_path / "cat")
    assert main(["moonboard2016", "import", "--scrape", str(scrape), "--out", catalogue]) == 0
    assert "1 problems (1 benchmarks)" in capsys.readouterr().out
    code = main(
        ["solve", "--catalogue", catalogue, "--name", "CLI Catalogue Problem", "--height", "175"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "start  L D5  R H5" in out


def test_solve_without_a_problem_source_explains_what_is_needed(capsys):
    assert main(["solve", "--height", "175"]) == 2
    assert "--catalogue and --name" in capsys.readouterr().err


def test_solve_accepts_saved_weights_and_rejects_a_bad_weights_file(tmp_path, capsys):
    problem = write(tmp_path, "p.json", PROBLEM)
    good = write(tmp_path, "w.json", {"skip": 0.5, "bump": 0.4})
    assert main(["solve", problem, "--height", "175", "--weights", good]) == 0
    capsys.readouterr()
    bad = write(tmp_path, "bad.json", {"skipping": 1})
    assert main(["solve", problem, "--height", "175", "--weights", bad]) == 2
    assert "Unknown weight 'skipping'" in capsys.readouterr().err


def test_photo_names_the_lit_problem_and_draws_on_the_image(tmp_path, capsys):
    raw = {
        "1": {
            "url": "https://moonboard.com/Problems/View/1/photo-problem",
            "start": [[5, 4]],
            "mid": [[4, 7], [7, 9], [6, 12], [4, 14]],
            "end": [[6, 17]],
            "grade": "6B+",
            "is_benchmark": True,
            "repeats": 5,
        }
    }
    scrape = tmp_path / "scrape"
    scrape.write_bytes(pickle.dumps(raw))
    catalogue = str(tmp_path / "cat")
    assert main(["moonboard2016", "import", "--scrape", str(scrape), "--out", catalogue]) == 0
    camera = Homography(((4.6, 0.5, 90.0), (-0.3, -4.9, 1750.0), (0.0003, -0.0006, 1.0)))
    image = np.full((1920, 1080, 3), (150, 190, 215), dtype=np.uint8)
    lights = [("F5", (40, 255, 40)), ("G18", (30, 30, 255))]
    lights += [(hold, (255, 60, 30)) for hold in ("E8", "H10", "G13", "E15")]
    for hold, bgr in lights:
        pixel = camera.apply(moonboard_led_position(hold))
        cv2.circle(image, (int(pixel.x), int(pixel.y)), 7, bgr, -1)
    photo, out = tmp_path / "board.png", tmp_path / "beta.png"
    cv2.imwrite(str(photo), image)
    capsys.readouterr()
    code = main(
        ["photo", str(photo), "--catalogue", catalogue, "--height", "170", "--out", str(out)]
    )
    printed = capsys.readouterr().out
    assert code == 0
    assert "read as: photo problem (6B+), 6 of 6 lights seen" in printed
    assert "start  L F5  R F5" in printed
    assert out.exists()


def test_photo_explains_an_unreadable_image(tmp_path, capsys):
    bad = tmp_path / "not-an-image.jpg"
    bad.write_text("nope")
    assert main(["photo", str(bad), "--catalogue", str(tmp_path), "--height", "170"]) == 2
    assert "as an image" in capsys.readouterr().err


def test_photo_report_names_a_tie_once_and_keeps_the_other_candidates(capsys):
    def candidate(name, matched, expected, explained):
        registration = SimpleNamespace(matched=matched, expected=expected, explained=explained)
        return SimpleNamespace(record={"name": name, "grade": "6C"}, registration=registration)

    # Ranked by share of LEDs seen: "between" (6 of 8) sits ahead of the tie (5 of 7).
    best, between, tied = (
        candidate("best", 5, 6, 1.0),
        candidate("between", 6, 8, 0.9),
        candidate("tied", 5, 7, 1.0),
    )
    _report_identification([best, between, tied])
    out = capsys.readouterr().out
    assert "read as: best (6C), 5 of 6 lights seen" in out
    assert "The visible lights fit tied just as well" in out
    assert "also possible: between (6C)" in out
    assert "also possible: tied" not in out
