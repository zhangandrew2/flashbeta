import json

from flashbeta.beta import Hand, Move
from flashbeta.board import moonboard_position
from flashbeta.problem import problem_from_dict
from flashbeta.video.extract import assess, read_track
from flashbeta.video.homography import Homography
from flashbeta.video.pose import LIMBS, PoseTrack
from flashbeta.video.usage import ExtractedBeta

L, R = Hand.LEFT, Hand.RIGHT
WALL_TO_PIXELS = Homography(((4.6, 0.5, 90.0), (-0.3, -4.9, 1750.0), (0.0003, -0.0006, 1.0)))
PROBLEM = problem_from_dict(
    {
        "name": "easy",
        "board": "moonboard",
        "angle_deg": 40,
        "holds": [
            {"id": "F5", "role": "start"},
            {"id": "E8"},
            {"id": "H10"},
            {"id": "D7", "role": "foot"},
            {"id": "G13", "role": "finish"},
        ],
    }
)
FPS = 30


def track_of(left, right):
    """A pose track where each hand sits on each listed hold for one second, in pixels."""
    track = PoseTrack(width=1080, height=1920, fps=FPS)
    frames = max(len(left), len(right)) * FPS
    track.times = [i / FPS for i in range(frames)]
    for limb in LIMBS:
        track.limbs[limb] = [None] * frames
    for limb, holds in (("left_hand", left), ("right_hand", right)):
        for i in range(frames):
            hold = holds[min(i // FPS, len(holds) - 1)]
            track.limbs[limb][i] = WALL_TO_PIXELS.apply(moonboard_position(hold))
    return track


def test_a_tracked_climb_reads_back_as_its_moves():
    track = track_of(["F5", "E8", "E8", "G13"], ["F5", "F5", "H10", "H10"])
    beta, contacts, visible, notes = read_track(track, PROBLEM, WALL_TO_PIXELS.inverse())
    assert notes == []
    assert (beta.left_start, beta.right_start) == ("F5", "F5")
    assert beta.moves == (Move(L, "E8"), Move(R, "H10"), Move(L, "G13"))
    assert [c.hold for c in contacts[R]] == ["F5", "H10"]
    assert visible == {L: 1.0, R: 1.0}
    assert assess(PROBLEM, beta, visible) == []


def test_a_hand_resting_near_a_foot_only_hold_is_not_a_move():
    track = track_of(["F5", "D7", "E8", "G13"], ["F5", "F5", "F5", "F5"])
    beta, _, _, _ = read_track(track, PROBLEM, WALL_TO_PIXELS.inverse())
    assert "D7" not in [move.hold for move in beta.moves]


def test_a_climb_that_stops_short_is_flagged():
    beta = ExtractedBeta("F5", "F5", (Move(L, "E8"),))
    assert assess(PROBLEM, beta, {L: 0.9, R: 0.9}) == ["no hand reached the finish hold"]


def test_a_hand_that_starts_off_the_start_holds_is_flagged():
    beta = ExtractedBeta("E8", "F5", (Move(R, "G13"),))
    issues = assess(PROBLEM, beta, {L: 0.9, R: 0.9})
    assert issues == ["L hand starts on E8, which is not a start hold"]


def test_a_hand_that_was_barely_tracked_is_flagged():
    beta = ExtractedBeta("F5", None, (Move(L, "G13"),))
    issues = assess(PROBLEM, beta, {L: 0.9, R: 0.1})
    assert "R hand tracked in under 30% of frames" in issues
    assert "R hand never settled on a hold" in issues


def test_a_hand_first_seen_off_the_start_is_assumed_to_have_started_on_it():
    # The right hand's time on F5 was never tracked: its first clear contact is H10.
    track = track_of(["F5", "E8", "E8", "G13"], ["H10", "H10", "H10", "H10"])
    beta, _, visible, notes = read_track(track, PROBLEM, WALL_TO_PIXELS.inverse())
    assert (beta.left_start, beta.right_start) == ("F5", "F5")
    assert beta.moves == (Move(R, "H10"), Move(L, "E8"), Move(L, "G13"))
    assert notes == ["R hand assumed to start on F5"]
    assert assess(PROBLEM, beta, visible) == []


def test_a_sequence_that_jumps_the_whole_board_is_flagged_as_missing_moves():
    tall = problem_from_dict(
        {
            "name": "tall",
            "board": "moonboard",
            "holds": [
                {"id": "F5", "role": "start"},
                {"id": "E10"},
                {"id": "I18", "role": "finish"},
            ],
        }
    )
    beta = ExtractedBeta("F5", "F5", (Move(R, "I18"),))
    issues = assess(tall, beta, {L: 0.9, R: 0.9})
    assert len(issues) == 1
    assert "moves missing" in issues[0]


def test_a_saved_board_location_is_reused_instead_of_reading_the_video(tmp_path):
    from flashbeta.video.extract import _cached_registration  # noqa: PLC0415

    cache = tmp_path / "registration.json"
    matrix = [list(row) for row in WALL_TO_PIXELS.inverse().matrix]
    cache.write_text(json.dumps({"matrix": matrix, "error_cm": 0.4, "matched": 6, "expected": 6}))
    # The video path does not exist: reading it would fail, so the cache must have been used.
    registration = _cached_registration(tmp_path / "missing.mp4", PROBLEM, cache)
    assert (registration.error_cm, registration.matched) == (0.4, 6)
    assert registration.homography.matrix == WALL_TO_PIXELS.inverse().matrix
