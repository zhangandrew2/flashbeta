import pytest

from flashbeta.board import (
    Point,
    moonboard_hold_id,
    moonboard_led_position,
    moonboard_position,
)
from flashbeta.errors import InvalidProblem


def test_a1_is_the_origin():
    assert moonboard_position("A1") == Point(0.0, 0.0)


def test_holds_sit_on_a_twenty_centimetre_grid_within_a_panel():
    assert moonboard_position("F5") == Point(100.0, 80.0)
    assert moonboard_position("K6") == Point(200.0, 100.0)


def test_rows_either_side_of_a_panel_join_are_twenty_two_centimetres_apart():
    assert moonboard_position("A7").y - moonboard_position("A6").y == 22.0
    assert moonboard_position("A13").y - moonboard_position("A12").y == 22.0
    assert moonboard_position("A8").y - moonboard_position("A7").y == 20.0
    assert moonboard_position("K18") == Point(200.0, 344.0)


def test_each_led_is_ten_centimetres_below_its_hold():
    assert moonboard_led_position("F5") == Point(100.0, 70.0)


def test_hold_id_from_column_and_row():
    assert moonboard_hold_id(5, 5) == "F5"
    assert moonboard_hold_id(10, 18) == "K18"


def test_hold_ids_are_case_insensitive():
    assert moonboard_position("f5") == moonboard_position("F5")


@pytest.mark.parametrize("hold_id", ["L1", "A0", "A19", "5F", "", "A1.5"])
def test_holds_off_the_board_are_rejected(hold_id):
    with pytest.raises(InvalidProblem):
        moonboard_position(hold_id)


def test_distance_is_euclidean():
    assert Point(0, 0).distance_to(Point(30, 40)) == pytest.approx(50.0)
