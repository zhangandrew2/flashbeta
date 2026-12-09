"""Work out the camera-to-wall mapping for a video from the board's lit LEDs.

Two cases. When the problem is known, its LEDs are matched to the detected ones by trying
assignments and keeping the one that fits a single camera mapping. When the problem is not
known but the camera is roughly known (from another clip of the same board), the LEDs are
snapped to the nearest LED positions on the board, which also reveals the problem.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

from flashbeta.board import (
    MOONBOARD_COLUMNS,
    MOONBOARD_ROWS,
    Point,
    moonboard_hold_id,
    moonboard_led_position,
    moonboard_position,
)
from flashbeta.errors import FlashbetaError, InvalidProblem
from flashbeta.problem import Hold, Problem, Role
from flashbeta.video.homography import Homography, fit_homography
from flashbeta.video.leds import Led

MIN_MATCHED = 5  # four points always fit exactly, so a fifth is needed to trust the mapping
MATCH_TOLERANCE_CM = 6.0
MAX_ERROR_CM = 3.0
SNAP_TOLERANCE_CM = 7.0
_GOOD_ENOUGH_CM = 1.0
_MAX_SIDE_RATIO = 3.0  # opposite board edges differ by at most this factor in the image
_MAX_ASPECT_ERROR = 2.5  # and the board's height-to-width ratio is within this factor of true


class RegistrationFailed(FlashbetaError):
    """The LEDs seen in the video do not pin down where the camera is."""


@dataclass(frozen=True)
class Registration:
    """A pixel-to-wall mapping and how well the LEDs agree with it."""

    homography: Homography
    error_cm: float
    matched: int
    expected: int


def _expected_leds(problem: Problem) -> list[tuple[Role, Point]]:
    if problem.board != "moonboard":
        raise InvalidProblem("LED registration only knows the MoonBoard layout so far.")
    return [
        (hold.role, moonboard_led_position(hold.id))
        for hold in problem.holds
        if hold.role is not Role.FOOT
    ]


def _board_outline(homography: Homography) -> list[Point] | None:
    """Where the corner holds A1, K1, K18 and A18 land in the image under this mapping."""
    try:
        to_pixels = homography.inverse()
        return [to_pixels.apply(moonboard_position(c)) for c in ("A1", "K1", "K18", "A18")]
    except (InvalidProblem, ValueError):
        return None


def _is_plausible(homography: Homography) -> bool:
    """Whether this could be a real camera's view of the board.

    Four points always fit some mapping exactly, including wildly distorted ones. A real view
    shows the board as a convex quadrilateral, mirrored top to bottom (image y points down),
    with opposite sides of comparable length and roughly the board's proportions.
    """
    outline = _board_outline(homography)
    if outline is None:
        return False
    turns = []
    for i in range(4):
        a, b, c = outline[i], outline[(i + 1) % 4], outline[(i + 2) % 4]
        turns.append((b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x))
    if not all(turn < 0 for turn in turns):  # convex, and wound the way a mirror image is
        return False
    bottom, right, top, left = (outline[i].distance_to(outline[(i + 1) % 4]) for i in range(4))
    if min(bottom, right, top, left) <= 0:
        return False
    true_aspect = moonboard_position("A18").y / moonboard_position("K1").x
    aspect = ((left + right) / (top + bottom)) / true_aspect
    return (
        1 / _MAX_SIDE_RATIO <= top / bottom <= _MAX_SIDE_RATIO
        and 1 / _MAX_SIDE_RATIO <= left / right <= _MAX_SIDE_RATIO
        and 1 / _MAX_ASPECT_ERROR <= aspect <= _MAX_ASPECT_ERROR
    )


def _greedy_match(
    homography: Homography, expected: Sequence[tuple[Role, Point]], leds: Sequence[Led]
) -> list[tuple[int, int, float]]:
    """Pair each expected LED with the nearest unused detection of its colour, closest first."""
    try:
        mapped = [homography.apply(led.position) for led in leds]
    except InvalidProblem:
        return []
    candidates = sorted(
        (wall.distance_to(mapped[j]), i, j)
        for i, (role, wall) in enumerate(expected)
        for j, led in enumerate(leds)
        if led.role is role
    )
    used_expected: set[int] = set()
    used_leds: set[int] = set()
    pairs = []
    for distance, i, j in candidates:
        if distance > MATCH_TOLERANCE_CM:
            break
        if i in used_expected or j in used_leds:
            continue
        used_expected.add(i)
        used_leds.add(j)
        pairs.append((i, j, distance))
    return pairs


def _hypotheses(expected: Sequence[tuple[Role, Point]], leds: Sequence[Led]):
    """Every way to pair four expected LEDs with four detections of the right colours."""
    for chosen in itertools.combinations(range(len(expected)), 4):
        options = [[j for j, led in enumerate(leds) if led.role is expected[i][0]] for i in chosen]
        for picks in itertools.product(*options):
            if len(set(picks)) == 4:
                yield chosen, picks


def register_from_leds(leds: Sequence[Led], problem: Problem) -> Registration:
    """Find the camera mapping that puts the detected LEDs on this problem's holds."""
    expected = _expected_leds(problem)
    if len(leds) < MIN_MATCHED or len(expected) < MIN_MATCHED:
        raise RegistrationFailed(
            f"Found {len(leds)} lit LEDs for a problem with {len(expected)} holds. "
            f"At least {MIN_MATCHED} of each are needed to locate the board."
        )
    best: tuple[int, float, list[tuple[int, int, float]]] | None = None
    for chosen, picks in _hypotheses(expected, leds):
        try:
            guess = fit_homography(
                [leds[j].position for j in picks], [expected[i][1] for i in chosen]
            )
        except InvalidProblem:
            continue
        if not _is_plausible(guess):
            continue
        pairs = _greedy_match(guess, expected, leds)
        if len(pairs) < MIN_MATCHED:
            continue
        mean = sum(distance for _, _, distance in pairs) / len(pairs)
        if best is None or (len(pairs), -mean) > (best[0], -best[1]):
            best = (len(pairs), mean, pairs)
            if len(pairs) == len(expected) and mean < _GOOD_ENOUGH_CM:
                break
    if best is None:
        raise RegistrationFailed("The lit LEDs do not line up with this problem's holds.")
    return _refit(best[2], expected, leds)


def _refit(
    pairs: Sequence[tuple[int, int, float]],
    expected: Sequence[tuple[Role, Point]],
    leds: Sequence[Led],
) -> Registration:
    pixels = [leds[j].position for _, j, _ in pairs]
    wall = [expected[i][1] for i, _, _ in pairs]
    homography = fit_homography(pixels, wall)
    errors = [homography.apply(p).distance_to(w) for p, w in zip(pixels, wall, strict=True)]
    error = sum(errors) / len(errors)
    if error > MAX_ERROR_CM or not _is_plausible(homography):
        raise RegistrationFailed(
            f"The best fit leaves the LEDs {error:.1f} cm from where they should be, "
            "or needs a camera view that is not physically plausible."
        )
    return Registration(homography, error, len(pairs), len(expected))


def _nearest_led_site(point: Point) -> tuple[str, Point, float]:
    """The hold whose LED is closest to a wall point, with that LED's position and distance."""
    best: tuple[float, str, Point] | None = None
    for column in range(len(MOONBOARD_COLUMNS)):
        for row in range(1, MOONBOARD_ROWS + 1):
            hold_id = moonboard_hold_id(column, row)
            site = moonboard_led_position(hold_id)
            distance = site.distance_to(point)
            if best is None or distance < best[0]:
                best = (distance, hold_id, site)
    assert best is not None
    return best[1], best[2], best[0]


def snap_to_board(
    leds: Sequence[Led], initial: Homography, rounds: int = 5
) -> tuple[Registration, dict[str, Role]]:
    """Refine a rough camera mapping by snapping each LED to the nearest LED site on the board.

    Returns the refined mapping and the holds that are lit, with their roles: the problem.
    """
    if len(leds) < MIN_MATCHED:
        raise RegistrationFailed(
            f"Found {len(leds)} lit LEDs. At least {MIN_MATCHED} are needed to locate the board."
        )
    homography = initial
    for _ in range(rounds):
        snapped = [_nearest_led_site(homography.apply(led.position)) for led in leds]
        kept = [(led, site) for led, (_, site, d) in zip(leds, snapped, strict=True) if d <= 15.0]
        if len(kept) < MIN_MATCHED:
            raise RegistrationFailed("The lit LEDs are not where this camera position predicts.")
        homography = fit_homography([led.position for led, _ in kept], [site for _, site in kept])
    lit: dict[str, Role] = {}
    errors = []
    for led in leds:
        hold_id, _, distance = _nearest_led_site(homography.apply(led.position))
        if distance <= SNAP_TOLERANCE_CM and hold_id not in lit:
            lit[hold_id] = led.role
            errors.append(distance)
    if len(lit) < MIN_MATCHED:
        raise RegistrationFailed("Too few LEDs land on the board's LED positions.")
    error = sum(errors) / len(errors)
    if error > MAX_ERROR_CM:
        raise RegistrationFailed(f"The LEDs sit {error:.1f} cm off the board's LED positions.")
    return Registration(homography, error, len(lit), len(leds)), lit


def problem_from_lit_holds(name: str, lit: dict[str, Role], angle_deg: float = 40.0) -> Problem:
    """Build a MoonBoard problem from the holds whose LEDs are lit."""
    from flashbeta.board import MOONBOARD_KICKBOARD_Y_CM  # noqa: PLC0415

    holds = tuple(Hold(hold_id, moonboard_position(hold_id), role) for hold_id, role in lit.items())
    return Problem(
        name=name,
        holds=holds,
        angle_deg=angle_deg,
        board="moonboard",
        kickboard_y_cm=MOONBOARD_KICKBOARD_Y_CM,
    )
