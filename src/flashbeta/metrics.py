"""How close a predicted beta is to one a climber actually used."""

from __future__ import annotations

from collections.abc import Sequence

from flashbeta.beta import Move


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance: the fewest insertions, deletions and substitutions turning a into b."""
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (item_a != item_b),
                )
            )
        previous = current
    return previous[-1]


def sequence_similarity(
    predicted: Sequence[Move], truth: Sequence[Move], *, ignore_hand: bool = False
) -> float:
    """1.0 for the same sequence, 0.0 for nothing in common: 1 - edit distance / longer length.

    With ignore_hand, only the order of holds is compared, not which hand took each one.
    """
    if ignore_hand:
        left = [move.hold for move in predicted]
        right = [move.hold for move in truth]
    else:
        left, right = list(predicted), list(truth)
    longest = max(len(left), len(right))
    if longest == 0:
        return 1.0
    return 1.0 - edit_distance(left, right) / longest
