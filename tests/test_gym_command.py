import json
from types import SimpleNamespace

import cv2

from flashbeta.cli import main


def fake_detector(detections):
    return SimpleNamespace(detect=lambda image, min_score: detections)


def test_holds_reports_colours_and_writes_the_picked_problem(
    gym_wall, tmp_path, monkeypatch, capsys
):
    image, detections = gym_wall
    photo = tmp_path / "wall.png"
    cv2.imwrite(str(photo), image)
    monkeypatch.setattr(
        "flashbeta.gym.command.load_detector", lambda models: fake_detector(detections)
    )
    marked, listing = tmp_path / "marked.png", tmp_path / "holds.json"
    code = main(
        ["holds", str(photo), "--colour", "Red", "--out", str(marked), "--json", str(listing)]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Found 3 holds and 1 volume." in out
    assert "Picked 2 red holds, numbered from the lowest." in out
    assert cv2.imread(str(marked)).shape == image.shape
    data = json.loads(listing.read_text())
    assert [hold["colour"] for hold in data["holds"]] == ["red", "red", "blue", "black"]
    assert data["picked"] == [1, 0]


def test_holds_picks_the_problem_of_the_hold_at_a_point(gym_wall, tmp_path, monkeypatch, capsys):
    image, detections = gym_wall
    photo = tmp_path / "wall.png"
    cv2.imwrite(str(photo), image)
    monkeypatch.setattr(
        "flashbeta.gym.command.load_detector", lambda models: fake_detector(detections)
    )
    assert main(["holds", str(photo), "--at", "150,100"]) == 0
    assert "Picked 1 blue holds" in capsys.readouterr().out


def test_holds_explains_an_unknown_colour(gym_wall, tmp_path, monkeypatch, capsys):
    image, detections = gym_wall
    photo = tmp_path / "wall.png"
    cv2.imwrite(str(photo), image)
    monkeypatch.setattr(
        "flashbeta.gym.command.load_detector", lambda models: fake_detector(detections)
    )
    assert main(["holds", str(photo), "--colour", "magenta"]) == 2
    assert "Unknown colour 'magenta'" in capsys.readouterr().err


def test_holds_explains_an_unreadable_photo(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("flashbeta.gym.command.load_detector", lambda models: fake_detector([]))
    photo = tmp_path / "notes.txt"
    photo.write_text("not a photo")
    assert main(["holds", str(photo)]) == 2
    assert "Could not read" in capsys.readouterr().err
