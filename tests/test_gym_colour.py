import cv2
import numpy as np
import pytest

from flashbeta.gym.colour import colour_name, hold_colour, occupancy, to_lab


def lab_of(bgr):
    return to_lab(np.array([[bgr]], dtype=np.uint8))[0, 0]


@pytest.mark.parametrize(
    ("bgr", "name"),
    [
        ((0, 0, 220), "red"),
        ((180, 105, 255), "pink"),
        ((0, 140, 255), "orange"),
        ((0, 230, 255), "yellow"),
        ((40, 160, 40), "green"),
        ((170, 150, 0), "teal"),
        ((200, 80, 20), "blue"),
        ((150, 40, 120), "purple"),
        ((25, 25, 25), "black"),
        ((130, 130, 130), "grey"),
        ((240, 240, 240), "white"),
    ],
)
def test_names_plain_colours(bgr, name):
    assert colour_name(lab_of(bgr)) == name


def wall_with_hold(wall, hold, radius=30):
    image = np.full((200, 200, 3), wall, dtype=np.uint8)
    cv2.circle(image, (100, 100), radius, hold, -1)
    return image


@pytest.mark.parametrize(
    ("wall", "hold", "name"),
    [
        ((200, 200, 200), (0, 0, 220), "red"),
        ((120, 170, 210), (200, 80, 20), "blue"),  # blue on plywood
        ((90, 90, 90), (240, 240, 240), "white"),
        ((235, 235, 235), (30, 30, 30), "black"),
    ],
)
def test_reads_the_hold_not_the_wall_around_it(wall, hold, name):
    image = wall_with_hold(wall, hold)
    box = (65, 65, 135, 135)
    colour = hold_colour(to_lab(image), box, occupancy(image.shape, [box]))
    assert colour_name(colour) == name


def test_a_small_hold_in_a_large_box_still_reads_as_the_hold():
    image = wall_with_hold((200, 200, 200), (0, 0, 220), radius=20)
    box = (40, 40, 160, 160)
    colour = hold_colour(to_lab(image), box, occupancy(image.shape, [box]))
    assert colour_name(colour) == "red"


def test_a_hold_in_shadow_keeps_its_colour():
    image = wall_with_hold((200, 200, 200), (0, 0, 220))
    cv2.ellipse(image, (100, 120), (30, 12), 0, 0, 360, (60, 60, 60), -1)  # shadow below
    cv2.circle(image, (100, 95), 26, (0, 0, 220), -1)
    box = (65, 60, 135, 140)
    colour = hold_colour(to_lab(image), box, occupancy(image.shape, [box]))
    assert colour_name(colour) == "red"


def test_occupancy_marks_only_pixels_inside_boxes():
    mask = occupancy((10, 10, 3), [(2, 3, 5, 6)])
    assert mask.sum() == 9
    assert mask[3, 2]
    assert not mask[6, 5]
