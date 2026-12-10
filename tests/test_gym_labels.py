import copy

import pytest

from flashbeta.errors import FlashbetaError
from flashbeta.gym import labels
from flashbeta.gym.wall import colour_holds


@pytest.fixture
def label(gym_wall):
    image, detections = gym_wall
    return labels.draft("wall.png", 300, 300, colour_holds(image, detections))


def test_a_draft_lists_every_detection_with_nothing_labelled(label):
    assert [hold["colour"] for hold in label["holds"]] == ["red", "red", "blue", "black"]
    assert label["holds"][3]["volume"]
    assert not any(hold["in_problem"] or hold["type"] or hold["role"] for hold in label["holds"])
    assert labels.validate(label, "wall.png") == {**label, "seconds": 0.0}


def test_progress_needs_every_problem_hold_typed_and_a_start_and_finish(label):
    first, second = label["holds"][0], label["holds"][1]
    first.update(in_problem=True, type="jug", role="start")
    second.update(in_problem=True, type="crimp")
    assert labels.progress(label)["done"] is False
    second["role"] = "finish"
    assert labels.progress(label) == {
        "holds": 2, "typed": 2, "starts": 1, "finishes": 1, "seconds": 0, "done": True
    }  # fmt: skip
    second["not_a_hold"] = True
    assert labels.progress(label)["holds"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda label: label.update(photo="other.png"), "another photo"),
        (lambda label: label["holds"][0].update(type="banana"), "type must be one of"),
        (lambda label: label["holds"][0].update(role="middle"), "role must be start or finish"),
        (lambda label: label["holds"][0].update(box=[10, 10, 400, 20]), "runs off the photo"),
        (lambda label: label["holds"][0].update(box=[10, 10, 5, 20]), "runs off the photo"),
        (lambda label: label["holds"][0].update(source="guess"), "source must be"),
        (lambda label: label["holds"][0].update(in_problem="yes"), "bad hold flags"),
        (lambda label: label.update(seconds=-1), "time spent"),
        (lambda label: label.update(version=2), "version"),
    ],
)
def test_rejects_a_malformed_label(label, change, message):
    broken = copy.deepcopy(label)
    change(broken)
    with pytest.raises(FlashbetaError, match=message):
        labels.validate(broken, "wall.png")


def test_keeps_only_known_fields_and_trims_long_text(label):
    label["extra"] = "dropped"
    label["holds"][0]["extra"] = "dropped"
    label["problem"]["notes"] = "x" * 1000
    clean = labels.validate(label, "wall.png")
    assert "extra" not in clean
    assert "extra" not in clean["holds"][0]
    assert len(clean["problem"]["notes"]) == labels.MAX_TEXT


def test_saves_and_loads_a_label_next_to_the_photo(label, tmp_path):
    photo = tmp_path / "wall.png"
    path = labels.label_path(photo)
    labels.save(path, label)
    assert path == tmp_path / "labels" / "wall.json"
    assert labels.load(path) == label
    assert not path.with_suffix(".part").exists()


def test_lists_only_photos_it_can_read(tmp_path):
    for name in ("b.JPG", "a.png", "c.heic", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    assert [path.name for path in labels.photos_in(tmp_path)] == ["a.png", "b.JPG"]
