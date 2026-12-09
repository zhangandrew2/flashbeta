import pytest

from flashbeta.beta import Hand, Move
from flashbeta.metrics import edit_distance, sequence_similarity

L, R = Hand.LEFT, Hand.RIGHT


def moves(*pairs):
    return tuple(Move(hand, hold) for hand, hold in pairs)


def test_edit_distance_counts_insertions_deletions_and_substitutions():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0


def test_identical_sequences_score_one():
    beta = moves((L, "F8"), (R, "G12"))
    assert sequence_similarity(beta, beta) == 1.0


def test_disjoint_sequences_of_equal_length_score_zero():
    assert sequence_similarity(moves((L, "A1"), (R, "B2")), moves((L, "C3"), (R, "D4"))) == 0.0


def test_one_wrong_move_in_four_scores_three_quarters():
    truth = moves((L, "F8"), (R, "G12"), (L, "E15"), (R, "F18"))
    predicted = moves((L, "F8"), (R, "G12"), (L, "D15"), (R, "F18"))
    assert sequence_similarity(predicted, truth) == pytest.approx(0.75)


def test_ignoring_hands_compares_hold_order_only():
    truth = moves((L, "F8"), (R, "G12"))
    predicted = moves((R, "F8"), (L, "G12"))
    assert sequence_similarity(predicted, truth) == 0.0
    assert sequence_similarity(predicted, truth, ignore_hand=True) == 1.0


def test_empty_sequences():
    assert sequence_similarity((), ()) == 1.0
    assert sequence_similarity((), moves((L, "F8"))) == 0.0
