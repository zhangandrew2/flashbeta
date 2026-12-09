import random

from flashbeta.beta import Hand, Move
from flashbeta.board import Point
from flashbeta.video.usage import UsageSettings, detect_contacts, extract_beta

L, R = Hand.LEFT, Hand.RIGHT
FPS = 30
HOLDS = {
    "A": Point(60, 80),
    "B": Point(120, 80),
    "C": Point(100, 140),
    "D": Point(40, 180),
    "E": Point(120, 220),
}


def hand_track(schedule, *, fps=FPS, noise=0.0, seed=0, start_s=0.0):
    """Samples for a hand that holds each (hold, seconds) in turn, moving for 0.3 s in between."""
    rng = random.Random(seed)
    samples = []
    time_s = start_s
    previous = None
    for hold, seconds in schedule:
        centre = HOLDS[hold] if isinstance(hold, str) else hold
        if previous is not None:
            for step in range(1, int(0.3 * fps)):
                t = step / (0.3 * fps)
                samples.append(
                    (
                        time_s,
                        Point(
                            previous.x + (centre.x - previous.x) * t,
                            previous.y + (centre.y - previous.y) * t,
                        ),
                    )
                )
                time_s += 1 / fps
        for _ in range(int(seconds * fps)):
            jitter = Point(centre.x + rng.gauss(0, noise), centre.y + rng.gauss(0, noise))
            samples.append((time_s, jitter))
            time_s += 1 / fps
        previous = centre
    return samples


def holds_of(contacts):
    return [contact.hold for contact in contacts]


def test_a_hand_that_dwells_on_each_hold_gives_them_in_order():
    contacts = detect_contacts(hand_track([("A", 1.0), ("C", 0.8), ("E", 1.2)]), HOLDS)
    assert holds_of(contacts) == ["A", "C", "E"]
    assert contacts[0].start_s == 0.0


def test_a_hold_passed_on_the_way_is_not_a_contact():
    # A to E passes straight through C's neighbourhood without stopping.
    passing = hand_track([("A", 1.0), (Point(100, 140), 0.1), ("E", 1.0)])
    assert holds_of(detect_contacts(passing, HOLDS)) == ["A", "E"]


def test_jitter_within_the_radius_does_not_split_a_contact():
    noisy = hand_track([("A", 1.0), ("C", 1.0)], noise=2.5, seed=4)
    assert holds_of(detect_contacts(noisy, HOLDS)) == ["A", "C"]


def test_a_short_dropout_does_not_split_a_contact_but_leaves_no_phantom_move():
    samples = hand_track([("A", 2.0)])
    dropped = [(t, None if 0.8 <= t < 0.95 else p) for t, p in samples]
    assert holds_of(detect_contacts(dropped, HOLDS)) == ["A"]


def test_readjusting_on_the_same_hold_is_one_contact():
    samples = hand_track([("A", 0.6), (Point(60, 110), 0.4), ("A", 0.6)])
    assert holds_of(detect_contacts(samples, HOLDS)) == ["A"]


def test_positions_far_from_every_hold_give_no_contacts():
    samples = [(i / FPS, Point(300, 300)) for i in range(90)]
    assert detect_contacts(samples, HOLDS) == []


def test_radius_and_dwell_are_configurable():
    near_miss = [(i / FPS, Point(60, 98)) for i in range(60)]
    assert detect_contacts(near_miss, HOLDS) == []
    assert holds_of(detect_contacts(near_miss, HOLDS, UsageSettings(radius=20))) == ["A"]
    brief = hand_track([("A", 0.2)])
    assert detect_contacts(brief, HOLDS) == []
    assert holds_of(detect_contacts(brief, HOLDS, UsageSettings(dwell_s=0.1))) == ["A"]


def test_two_hands_merge_into_one_sequence_in_time_order():
    left = hand_track([("A", 2.0), ("D", 3.0)])
    right = hand_track([("B", 1.0), ("C", 2.5), ("E", 1.0)])
    beta = extract_beta({L: left, R: right}, HOLDS)
    assert (beta.left_start, beta.right_start) == ("A", "B")
    assert beta.moves == (Move(R, "C"), Move(L, "D"), Move(R, "E"))


def test_a_hand_never_seen_has_no_start_and_no_moves():
    beta = extract_beta({L: hand_track([("A", 1.0), ("D", 1.0)])}, HOLDS)
    assert beta.right_start is None
    assert beta.moves == (Move(L, "D"),)


def test_a_brief_touch_counts_only_on_holds_marked_quick():
    touch = hand_track([("A", 1.0), ("E", 0.2)])
    assert holds_of(detect_contacts(touch, HOLDS)) == ["A"]
    assert holds_of(detect_contacts(touch, HOLDS, quick=frozenset({"E"}))) == ["A", "E"]


def test_a_hand_between_two_close_holds_does_not_flicker_between_them():
    close = {"low": Point(40, 240), "high": Point(40, 260)}
    # Settled just nearer "low", with jitter that crosses the midpoint again and again.
    wobble = [(i / FPS, Point(40, 249.5 + (1.5 if i % 2 else -1.5))) for i in range(90)]
    assert holds_of(detect_contacts(wobble, close)) == ["low"]


def test_a_hand_that_clearly_moves_to_the_neighbour_does_switch():
    close = {"low": Point(40, 240), "high": Point(40, 260)}
    samples = [(i / FPS, Point(40, 242 if i < 45 else 259)) for i in range(90)]
    assert holds_of(detect_contacts(samples, close)) == ["low", "high"]
