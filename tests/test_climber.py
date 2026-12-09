import pytest

from flashbeta.climber import HAND_DISTANCE_FRACTION, Climber
from flashbeta.errors import InvalidProblem


def test_span_defaults_to_height():
    assert Climber(height_cm=170).span_cm == 170


def test_explicit_span_is_kept():
    assert Climber(height_cm=170, span_cm=182).span_cm == 182


def test_max_hand_distance_is_a_fraction_of_span():
    climber = Climber(height_cm=170, span_cm=180)
    assert climber.max_hand_distance_cm == pytest.approx(180 * HAND_DISTANCE_FRACTION)


@pytest.mark.parametrize("height, span", [(0, None), (-170, None), (170, 0), (170, -5)])
def test_non_positive_measurements_are_rejected(height, span):
    with pytest.raises(InvalidProblem):
        Climber(height_cm=height, span_cm=span)
