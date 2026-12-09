from types import SimpleNamespace

import pytest

from flashbeta.board import Point
from flashbeta.video.pose import LIMBS, PoseTrack, limb_points


def landmarks(**overrides):
    """33 landmarks, all visible at the image centre unless overridden by index."""
    points = [SimpleNamespace(x=0.5, y=0.5, visibility=1.0) for _ in range(33)]
    for index, (x, y, visibility) in overrides.items():
        points[int(index[1:])] = SimpleNamespace(x=x, y=y, visibility=visibility)
    return points


def test_hand_is_the_middle_of_the_knuckles():
    found = limb_points(landmarks(i19=(0.2, 0.3, 1.0), i17=(0.3, 0.5, 1.0)), 1000, 2000)
    assert found["left_hand"] == Point(250.0, 800.0)


def test_hidden_knuckles_fall_back_to_a_point_past_the_wrist():
    found = limb_points(
        landmarks(
            i19=(0.2, 0.3, 0.1),
            i17=(0.3, 0.5, 0.1),
            i15=(0.4, 0.4, 1.0),
            i13=(0.4, 0.7, 1.0),
        ),
        1000,
        1000,
    )
    assert found["left_hand"].x == pytest.approx(400.0)
    assert found["left_hand"].y == pytest.approx(300.0)


def test_a_limb_that_is_not_visible_is_none():
    hidden = landmarks(
        i20=(0.5, 0.5, 0.0), i18=(0.5, 0.5, 0.0), i16=(0.5, 0.5, 0.0), i32=(0.5, 0.5, 0.2)
    )
    found = limb_points(hidden, 100, 100)
    assert found["right_hand"] is None
    assert found["right_foot"] is None
    assert found["left_foot"] == Point(50.0, 50.0)


def test_track_round_trips_through_json():
    track = PoseTrack(width=1080, height=1920, fps=30.0)
    track.times = [0.0, 0.0333]
    for limb in LIMBS:
        track.limbs[limb] = [Point(10.5, 20.25), None]
    restored = PoseTrack.from_json(track.to_json())
    assert restored.fps == 30.0
    assert restored.samples("left_hand") == [(0.0, Point(10.5, 20.2)), (0.0333, None)]
