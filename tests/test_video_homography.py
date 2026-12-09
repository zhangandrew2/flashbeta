import random

import pytest

from flashbeta.board import Point
from flashbeta.errors import InvalidProblem
from flashbeta.video.homography import Homography, fit_homography, reprojection_error

# A camera looking up at a MoonBoard from the left: a genuine perspective mapping.
CAMERA = Homography(((0.9, 0.12, -80.0), (-0.05, -1.1, 700.0), (0.0002, -0.0004, 1.0)))
WALL = [Point(0, 0), Point(200, 0), Point(200, 340), Point(0, 340), Point(100, 160), Point(40, 280)]
PIXELS = [CAMERA.inverse().apply(point) for point in WALL]


def test_four_corners_recover_the_mapping_exactly():
    fitted = fit_homography(PIXELS[:4], WALL[:4])
    for pixel, wall in zip(PIXELS, WALL, strict=True):
        mapped = fitted.apply(pixel)
        assert mapped.x == pytest.approx(wall.x, abs=1e-6)
        assert mapped.y == pytest.approx(wall.y, abs=1e-6)


def test_more_points_average_out_click_noise():
    rng = random.Random(7)
    noisy = [Point(p.x + rng.gauss(0, 1.5), p.y + rng.gauss(0, 1.5)) for p in PIXELS]
    fitted = fit_homography(noisy, WALL)
    assert reprojection_error(fitted, PIXELS, WALL) < 4.0


def test_inverse_round_trips():
    point = Point(123.0, 45.0)
    back = CAMERA.inverse().apply(CAMERA.apply(point))
    assert (back.x, back.y) == pytest.approx((point.x, point.y))


def test_too_few_points_are_rejected():
    with pytest.raises(InvalidProblem, match="four"):
        fit_homography(PIXELS[:3], WALL[:3])


def test_points_on_one_line_are_rejected():
    line = [Point(i * 10.0, i * 10.0) for i in range(5)]
    with pytest.raises(InvalidProblem, match="one line"):
        fit_homography(line, line)
