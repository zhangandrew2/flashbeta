import pytest

from flashbeta.board import Point, moonboard_position
from flashbeta.errors import InvalidProblem


def test_a1_is_the_origin():
    assert moonboard_position("A1") == Point(0.0, 0.0)


def test_holds_sit_on_a_twenty_centimetre_grid():
    assert moonboard_position("K18") == Point(200.0, 340.0)
    assert moonboard_position("F5") == Point(100.0, 80.0)


def test_hold_ids_are_case_insensitive():
    assert moonboard_position("f5") == moonboard_position("F5")


@pytest.mark.parametrize("hold_id", ["L1", "A0", "A19", "5F", "", "A1.5"])
def test_holds_off_the_board_are_rejected(hold_id):
    with pytest.raises(InvalidProblem):
        moonboard_position(hold_id)


def test_distance_is_euclidean():
    assert Point(0, 0).distance_to(Point(30, 40)) == pytest.approx(50.0)
