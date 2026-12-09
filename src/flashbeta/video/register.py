"""Work out the camera-to-wall mapping for a video from the board's lit LEDs.

Two cases. When the problem is known, rough matchings seeded from two LEDs at a time are
refined into a full camera fit, and the fit is accepted only if most of the lights it places
on the board belong to the problem. When the problem is not known but the camera is roughly
known (from another clip of the same board), the LEDs are snapped to the nearest LED
positions on the board, which also reveals the problem.
"""

from __future__ import annotations

import cmath
import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from flashbeta.board import (
    MOONBOARD_COLUMNS,
    MOONBOARD_LED_DROP_CM,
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
MAX_ERROR_CM = 2.0
# With some LEDs unmatched there is less evidence, so the fit has to be tighter.
MAX_PARTIAL_ERROR_CM = 1.0
# Measured on 60 real clips: with the right problem the share was never below 0.67; with a
# deliberately wrong problem, the one fit that got this far scored 0.19.
MIN_EXPLAINED_SHARE = 0.6
_EXPLAINED_WITHIN_CM = 3.0
_BOARD_MARGIN_CM = 12.0
SEED_TOLERANCE_CM = 22.0  # how far off a rough two-point guess may put an LED
MAX_SEED_ROTATION_DEG = 40.0
MAX_SEED_PAIRS = 14
_REFINE_ROUNDS = 4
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
    explained: float = 1.0  # share of on-board detections that are the problem's LEDs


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


def _explained_share(
    homography: Homography, expected: Sequence[tuple[Role, Point]], leds: Sequence[Led]
) -> float:
    """Of the detections this camera places on the board, the share that are the problem's LEDs.

    The decisive check. Some of a problem's LEDs are often hidden behind the climber, so a
    correct camera may match only five of nine. But under a correct camera, nearly everything
    that lands on the board is one of the problem's LEDs. Under a wrong one, the real LEDs
    land on the board in places the problem cannot account for.
    """
    left, right = -_BOARD_MARGIN_CM, moonboard_position("K1").x + _BOARD_MARGIN_CM
    bottom = -MOONBOARD_LED_DROP_CM - _BOARD_MARGIN_CM
    top = moonboard_position("A18").y + _BOARD_MARGIN_CM
    on_board = explained = 0
    for led in leds:
        try:
            wall = homography.apply(led.position)
        except InvalidProblem:
            continue
        if left <= wall.x <= right and bottom <= wall.y <= top:
            on_board += 1
            explained += any(wall.distance_to(site) <= _EXPLAINED_WITHIN_CM for _, site in expected)
    return explained / on_board if on_board else 0.0


def _seed_guesses(
    expected: Sequence[tuple[Role, Point]], leds: Sequence[Led]
) -> Iterator[list[tuple[int, int, float]]]:
    """Rough matchings from two LEDs at a time.

    Two correspondences fix a scaled rotation. That ignores perspective, so it only roughly
    predicts where the other LEDs are, but roughly is enough to pick out which detections
    belong to the board. Each guess is then refined with a full camera fit.
    """
    flipped = [complex(led.position.x, -led.position.y) for led in leds]
    wall = [complex(point.x, point.y) for _, point in expected]
    pairs = sorted(
        itertools.combinations(range(len(expected)), 2),
        key=lambda pair: -abs(wall[pair[0]] - wall[pair[1]]),
    )[:MAX_SEED_PAIRS]
    max_turn = math.radians(MAX_SEED_ROTATION_DEG)
    for a, b in pairs:
        for i, j in itertools.permutations(range(len(leds)), 2):
            if leds[i].role is not expected[a][0] or leds[j].role is not expected[b][0]:
                continue
            if flipped[i] == flipped[j]:
                continue
            turn = (wall[b] - wall[a]) / (flipped[j] - flipped[i])
            if abs(cmath.phase(turn)) > max_turn:
                continue
            mapped = [wall[a] + turn * (z - flipped[i]) for z in flipped]
            near = sorted(
                (abs(wall[e] - mapped[d]), e, d)
                for e in range(len(expected))
                for d in range(len(leds))
                if leds[d].role is expected[e][0]
            )
            used_e: set[int] = set()
            used_d: set[int] = set()
            guess = []
            for distance, e, d in near:
                if distance > SEED_TOLERANCE_CM:
                    break
                if e not in used_e and d not in used_d:
                    used_e.add(e)
                    used_d.add(d)
                    guess.append((e, d, distance))
            if len(guess) >= MIN_MATCHED:
                yield guess


def _refine(
    guess: Sequence[tuple[int, int, float]],
    expected: Sequence[tuple[Role, Point]],
    leds: Sequence[Led],
) -> list[tuple[int, int, float]] | None:
    """Fit a camera to a rough matching and re-match tightly under it, until it stops growing.

    The first fit comes from a rough guess, so it can leave real LEDs just outside the tight
    tolerance. Refitting on the LEDs it did match pulls those in.
    """
    pairs: list[tuple[int, int, float]] = list(guess)
    matched = 0
    for _ in range(_REFINE_ROUNDS):
        try:
            camera = fit_homography(
                [leds[d].position for _, d, _ in pairs], [expected[e][1] for e, _, _ in pairs]
            )
        except InvalidProblem:
            return None
        if not _is_plausible(camera):
            return None
        pairs = _greedy_match(camera, expected, leds)
        if len(pairs) < MIN_MATCHED:
            return None
        if len(pairs) <= matched:
            break
        matched = len(pairs)
    return pairs


def register_from_leds(leds: Sequence[Led], problem: Problem) -> Registration:
    """Find the camera mapping that puts the detected LEDs on this problem's holds.

    The detections may include many things that are not this board's LEDs, and some of the
    problem's LEDs may be hidden. A fit is accepted when at least five LEDs land within a
    couple of centimetres and most of the lights it places on the board are the problem's.
    """
    expected = _expected_leds(problem)
    if len(leds) < MIN_MATCHED or len(expected) < MIN_MATCHED:
        raise RegistrationFailed(
            f"Found {len(leds)} lit LEDs for a problem with {len(expected)} holds. "
            f"At least {MIN_MATCHED} of each are needed to locate the board."
        )
    best: tuple[int, float, list[tuple[int, int, float]]] | None = None
    tried: set[frozenset[tuple[int, int]]] = set()
    for guess in _seed_guesses(expected, leds):
        key = frozenset((e, d) for e, d, _ in guess)
        if key in tried:
            continue
        tried.add(key)
        pairs = _refine(guess, expected, leds)
        if pairs is None:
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
    limit = MAX_ERROR_CM if len(pairs) == len(expected) else MAX_PARTIAL_ERROR_CM
    if error > limit or not _is_plausible(homography):
        raise RegistrationFailed(
            f"The best fit leaves the LEDs {error:.1f} cm from where they should be, "
            "or needs a camera view that is not physically plausible."
        )
    explained = _explained_share(homography, expected, leds)
    if explained < MIN_EXPLAINED_SHARE:
        raise RegistrationFailed(
            f"Only {explained:.0%} of the lights seen on the board belong to this problem. "
            "The video probably shows a different problem."
        )
    return Registration(homography, error, len(pairs), len(expected), explained)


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
