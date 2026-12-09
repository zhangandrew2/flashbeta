import numpy as np

from flashbeta.beta import Hand
from flashbeta.board import moonboard_led_position
from flashbeta.climber import Climber
from flashbeta.moonboard2016 import to_problem
from flashbeta.solver import solve
from flashbeta.video.homography import Homography
from flashbeta.video.leds import Led
from flashbeta.video.photo import _HAND_BGR, _ROLE_BGR, draw_beta, equally_good, identify

WALL_TO_PIXELS = Homography(((4.6, 0.5, 90.0), (-0.3, -4.9, 1750.0), (0.0003, -0.0006, 1.0)))
COLOURS = {"start": "green", "hand": "blue", "finish": "red"}


def record(name, *holds):
    return {
        "id": name,
        "slug": name,
        "name": name,
        "grade": "6B+",
        "benchmark": True,
        "repeats": 1,
        "holds": [dict(zip(("id", "role"), hold.split(":"), strict=True)) for hold in holds],
    }


EASY = record("easy", "F5:start", "E8:hand", "H10:hand", "G13:hand", "E15:hand", "G18:finish")
OTHER = record("other", "B4:start", "J6:hand", "C11:hand", "K12:hand", "A16:hand", "I18:finish")
# The same as EASY with one more hold: its LEDs are all lit too, except one.
BIGGER = record(
    "bigger", "F5:start", "E8:hand", "H10:hand", "G13:hand", "E15:hand", "C12:hand", "G18:finish"
)


def lit(rec):
    return [
        Led(COLOURS[hold["role"]], WALL_TO_PIXELS.apply(moonboard_led_position(hold["id"])), 100)
        for hold in rec["holds"]
    ]


def test_the_lit_problem_is_picked_out_of_the_catalogue():
    found = identify(lit(EASY), [OTHER, BIGGER, EASY])
    assert found[0].record["name"] == "easy"
    assert "other" not in [item.record["name"] for item in found]


def test_a_problem_with_every_led_matched_ranks_above_one_with_a_led_missing():
    names = [item.record["name"] for item in identify(lit(EASY), [BIGGER, EASY])]
    assert names == ["easy", "bigger"]


def test_nothing_is_identified_when_no_problem_fits():
    assert identify(lit(EASY), [OTHER]) == []


def test_drawing_marks_each_hold_and_numbers_each_move():
    problem = to_problem(EASY)
    beta = solve(problem, Climber(height_cm=170))
    image = np.full((1920, 1080, 3), 200, dtype=np.uint8)
    drawn = draw_beta(image, WALL_TO_PIXELS.inverse(), problem, beta)
    assert drawn.shape == image.shape
    assert (image == 200).all()  # the original is untouched

    def has(colour):
        return bool((drawn == np.array(colour, dtype=np.uint8)).all(axis=2).any())

    for role in {hold.role for hold in problem.holds}:
        assert has(_ROLE_BGR[role])
    for hand in {move.hand for move in beta.moves}:
        assert has(_HAND_BGR[hand])
    assert Hand.LEFT in _HAND_BGR


def test_drawing_without_a_beta_only_rings_the_holds():
    problem = to_problem(EASY)
    image = np.full((1920, 1080, 3), 200, dtype=np.uint8)
    drawn = draw_beta(image, WALL_TO_PIXELS.inverse(), problem)
    changed = (drawn != image).any(axis=2).sum()
    assert 0 < changed < 0.02 * image.shape[0] * image.shape[1]


def test_with_every_led_of_the_best_problem_seen_there_is_no_tie():
    assert equally_good(identify(lit(EASY), [BIGGER, EASY])) == []


def test_problems_that_share_the_visible_lights_are_reported_as_a_tie():
    # The finish is hidden: the five lights left belong to both EASY and BIGGER.
    seen = [led for led in lit(EASY) if led.colour != "red"]
    found = identify(seen, [BIGGER, EASY])
    assert [item.record["name"] for item in found] == ["easy", "bigger"]
    assert [item.record["name"] for item in equally_good(found)] == ["bigger"]


def test_no_problem_means_no_tie():
    assert equally_good([]) == []
