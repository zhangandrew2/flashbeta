import numpy as np
import pytest

from flashbeta.errors import FlashbetaError
from flashbeta.gym.wall import colour_holds, draw, hold_at, pick, summary


def test_colours_every_hold_and_volume(gym_wall):
    image, detections = gym_wall
    holds = colour_holds(image, detections)
    assert [hold.name for hold in holds] == ["red", "red", "blue", "black"]


def test_picks_a_problem_by_colour_lowest_first_without_volumes(gym_wall):
    holds = colour_holds(*gym_wall)
    picked = pick(holds, "red")
    assert [hold.detection.centre for hold in picked] == [(200, 220), (60, 60)]
    assert pick(holds, "black") == []


def test_finds_the_hold_at_a_point_or_the_nearest_one(gym_wall):
    holds = colour_holds(*gym_wall)
    assert hold_at(holds, 150, 100).name == "blue"
    assert hold_at(holds, 75, 120).detection.centre == (60, 60)  # outside every box
    assert hold_at(holds, 260, 50).name != "black"  # volumes are skipped


def test_rejects_an_unknown_colour(gym_wall):
    holds = colour_holds(*gym_wall)
    with pytest.raises(FlashbetaError, match="Unknown colour 'magenta'"):
        pick(holds, "magenta")


def test_a_photo_with_no_holds_says_so():
    with pytest.raises(FlashbetaError, match="No holds"):
        hold_at([], 10, 10)


def test_summary_counts_holds_volumes_and_colours(gym_wall):
    holds = colour_holds(*gym_wall)
    assert summary(holds) == "Found 3 holds and 1 volume.\nHold colours: red 2, blue 1."


def test_drawing_a_problem_washes_out_everything_else(gym_wall):
    image, detections = gym_wall
    holds = colour_holds(image, detections)
    out = draw(image, holds, pick(holds, "red"))
    assert out.shape == image.shape
    assert (out[60, 60] == image[60, 60]).all()  # a picked hold keeps its colour
    assert out[100, 150].mean() > image[100, 150].mean() + 50  # the blue hold fades


def test_drawing_without_a_problem_outlines_every_hold(gym_wall):
    image, detections = gym_wall
    out = draw(image, colour_holds(image, detections))
    assert not np.array_equal(out[40, 40:80], image[40, 40:80])
    assert (out[60, 60] == image[60, 60]).all()
