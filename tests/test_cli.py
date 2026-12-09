import json
import pickle

from flashbeta.cli import main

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
