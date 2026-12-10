import json
from types import SimpleNamespace

import cv2

from flashbeta.cli import main
from flashbeta.gym import labels
from flashbeta.gym.label_command import prepare


def fake_detector(detections):
    return SimpleNamespace(detect=lambda image, min_score=0.5: detections)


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


def test_label_prepares_a_draft_for_each_new_photo_once(gym_wall, tmp_path, capsys):
    image, detections = gym_wall
    cv2.imwrite(str(tmp_path / "a.png"), image)
    (tmp_path / "broken.jpg").write_text("not a photo")
    made = []

    def make_detector():
        made.append(1)
        return fake_detector(detections)

    photos = prepare(tmp_path, make_detector)
    assert [photo.name for photo in photos] == ["a.png", "broken.jpg"]
    assert labels.load(tmp_path / "labels" / "a.json")["holds"][0]["colour"] == "red"
    out = capsys.readouterr().out
    assert "a.png: found 3 holds." in out
    assert "Skipped broken.jpg" in out
    (tmp_path / "broken.jpg").unlink()
    prepare(tmp_path, make_detector)
    assert made == [1]  # nothing new, so the detector is not loaded again


def test_label_explains_an_empty_folder_and_iphone_photos(tmp_path, capsys):
    (tmp_path / "IMG_0001.HEIC").write_bytes(b"")
    assert main(["label", str(tmp_path), "--no-browser"]) == 2
    captured = capsys.readouterr()
    assert "Skipped 1 HEIC photos" in captured.out
    assert "No .jpg or .png photos" in captured.err
    assert main(["label", str(tmp_path / "missing")]) == 2
    assert "is not a folder" in capsys.readouterr().err
