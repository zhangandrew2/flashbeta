import random

import numpy as np
import pytest

from flashbeta.board import Point, moonboard_led_position, moonboard_position
from flashbeta.problem import Role, problem_from_dict
from flashbeta.video.homography import Homography
from flashbeta.video.leds import Led, detect_leds
from flashbeta.video.register import (
    RegistrationFailed,
    problem_from_lit_holds,
    register_from_leds,
    snap_to_board,
)

# Wall centimetres to pixels for a camera low and left of a board, looking up at it.
WALL_TO_PIXELS = Homography(((4.6, 0.5, 90.0), (-0.3, -4.9, 1750.0), (0.0003, -0.0006, 1.0)))
COLOURS = {Role.START: "green", Role.HAND: "blue", Role.FINISH: "red"}
HOLDS = [("F5", "start"), ("E8", "hand"), ("H10", "hand"), ("G13", "hand"), ("E15", "hand")]
PROBLEM = problem_from_dict(
    {
        "name": "an easy problem",
        "board": "moonboard",
        "angle_deg": 40,
        "holds": [{"id": h, "role": r} for h, r in [*HOLDS, ("G18", "finish")]],
    }
)


def leds_for(problem, camera=WALL_TO_PIXELS, seed=1, noise=0.0):
    rng = random.Random(seed)
    leds = []
    for hold in problem.holds:
        pixel = camera.apply(moonboard_led_position(hold.id))
        jittered = Point(pixel.x + rng.gauss(0, noise), pixel.y + rng.gauss(0, noise))
        leds.append(Led(COLOURS[hold.role], jittered, 150))
    rng.shuffle(leds)
    return leds


def assert_maps_holds(registration, tolerance_cm=1.0):
    for hold in PROBLEM.holds:
        pixel = WALL_TO_PIXELS.apply(hold.position)
        assert registration.homography.apply(pixel).distance_to(hold.position) < tolerance_cm


def test_shuffled_leds_recover_the_camera():
    registration = register_from_leds(leds_for(PROBLEM), PROBLEM)
    assert registration.matched == 6
    assert registration.error_cm < 0.01
    assert_maps_holds(registration)


def test_pixel_noise_is_tolerated():
    registration = register_from_leds(leds_for(PROBLEM, noise=2.0), PROBLEM)
    assert registration.matched == 6
    assert_maps_holds(registration, tolerance_cm=4.0)


def test_a_stray_blue_light_is_ignored():
    leds = [*leds_for(PROBLEM), Led("blue", Point(40.0, 60.0), 90)]
    registration = register_from_leds(leds, PROBLEM)
    assert registration.matched == 6
    assert_maps_holds(registration)


def test_one_hidden_led_still_registers():
    leds = [led for led in leds_for(PROBLEM) if led.colour != "green"]
    registration = register_from_leds(leds, PROBLEM)
    assert (registration.matched, registration.expected) == (5, 6)
    assert_maps_holds(registration)


def test_too_few_leds_fail_with_a_reason():
    with pytest.raises(RegistrationFailed, match="At least 5"):
        register_from_leds(leds_for(PROBLEM)[:4], PROBLEM)


def test_leds_from_a_different_problem_do_not_register():
    other = problem_from_dict(
        {
            "name": "other",
            "board": "moonboard",
            "holds": [
                {"id": "B4", "role": "start"},
                {"id": "J6"},
                {"id": "C11"},
                {"id": "K12"},
                {"id": "A16"},
                {"id": "I18", "role": "finish"},
            ],
        }
    )
    with pytest.raises(RegistrationFailed):
        register_from_leds(leds_for(other), PROBLEM)


def test_snapping_from_a_nearby_camera_reads_the_problem_off_the_leds():
    nudged = Homography(((4.55, 0.48, 108.0), (-0.31, -4.86, 1738.0), (0.0003, -0.0006, 1.0)))
    leds = leds_for(PROBLEM, camera=nudged)
    registration, lit = snap_to_board(leds, WALL_TO_PIXELS.inverse())
    assert lit == {hold.id: hold.role for hold in PROBLEM.holds}
    assert registration.error_cm < 0.5
    rebuilt = problem_from_lit_holds("read from video", lit)
    assert {h.id: h.position for h in rebuilt.holds} == {
        h.id: moonboard_position(h.id) for h in PROBLEM.holds
    }


def test_snapping_from_a_camera_that_is_far_off_fails():
    far = Homography(((2.0, 0.0, 600.0), (0.0, -2.0, 900.0), (0.0, 0.0, 1.0)))
    with pytest.raises(RegistrationFailed):
        snap_to_board(leds_for(PROBLEM), far.inverse())


def plywood_with_dots(dots):
    image = np.full((1920, 1080, 3), (150, 190, 215), dtype=np.uint8)  # tan plywood, BGR
    yy, xx = np.ogrid[:1920, :1080]
    for x, y, radius, bgr in dots:
        image[(xx - x) ** 2 + (yy - y) ** 2 <= radius**2] = bgr
    return image


def test_detect_leds_finds_coloured_dots_and_ignores_the_wall():
    dots = {
        "green": (540, 1366, 7, (40, 255, 40)),
        "blue": (458, 1138, 7, (255, 60, 30)),
        "red": (629, 224, 7, (30, 30, 255)),
    }
    found = {led.colour: led.position for led in detect_leds(plywood_with_dots(dots.values()))}
    assert set(found) == {"green", "blue", "red"}
    for colour, (x, y, _, _) in dots.items():
        assert found[colour].distance_to(Point(x, y)) < 1.5


def test_detect_leds_finds_small_dim_dots_on_a_distant_board():
    # Only a few pixels across, as on a board filmed from further back.
    image = plywood_with_dots([(300, 400, 2, (230, 110, 60)), (700, 900, 2, (60, 70, 220))])
    assert sorted(led.colour for led in detect_leds(image)) == ["blue", "red"]


def test_detect_leds_ignores_a_large_coloured_area():
    # A blue crash pad is vivid but is not a small spot against its surroundings. The image is
    # softened as a lens would soften it: a perfectly hard synthetic edge leaves stray pixels.
    import cv2  # noqa: PLC0415

    image = cv2.GaussianBlur(plywood_with_dots([(540, 1700, 200, (255, 60, 30))]), (9, 9), 0)
    assert detect_leds(image) == []


def test_coloured_things_beside_the_board_do_not_stop_it_registering():
    # Thirty stray lights on the walls either side of the board, as in a busy gym.
    rng = random.Random(3)
    strays = []
    for colour in ("green", "blue", "red"):
        for _ in range(10):
            beside = Point(
                rng.choice([rng.uniform(-150, -40), rng.uniform(240, 350)]), rng.uniform(0, 340)
            )
            strays.append(Led(colour, WALL_TO_PIXELS.apply(beside), 10))
    registration = register_from_leds([*strays, *leds_for(PROBLEM)], PROBLEM)
    assert registration.matched == 6
    assert registration.explained == 1.0
    assert_maps_holds(registration)


def test_a_camera_that_leaves_real_lights_unexplained_is_rejected():
    # Six LEDs of PROBLEM plus the eight LEDs of another problem, all on the board: whatever
    # camera fits PROBLEM, most of what it places on the board is not PROBLEM's.
    other = problem_from_dict(
        {
            "name": "other",
            "board": "moonboard",
            "holds": [
                {"id": "B4", "role": "start"},
                *({"id": h} for h in ("J6", "C11", "K12", "A16", "D9", "I15", "B13", "J10", "C7")),
                {"id": "I18", "role": "finish"},
            ],
        }
    )
    with pytest.raises(RegistrationFailed, match="different problem"):
        register_from_leds([*leds_for(PROBLEM), *leds_for(other)], PROBLEM)


def test_three_hidden_leds_still_register_when_everything_seen_is_explained():
    big = problem_from_dict(
        {
            "name": "big",
            "board": "moonboard",
            "holds": [
                {"id": "J5", "role": "start"},
                *({"id": h} for h in ("G8", "F10", "F12", "J13", "H16", "G17")),
                {"id": "D18", "role": "finish"},
            ],
        }
    )
    seen = [led for led in leds_for(big) if led.colour != "green"][:5]
    registration = register_from_leds(seen, big)
    assert (registration.matched, registration.expected) == (5, 8)
    assert registration.explained == 1.0
