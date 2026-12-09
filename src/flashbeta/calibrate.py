"""Fit the solver's cost weights to recorded ascents, and measure how well that generalises."""

from __future__ import annotations

import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace

from flashbeta.beta import Move
from flashbeta.climber import Climber
from flashbeta.costs import HAND_PICKED, CostWeights
from flashbeta.errors import NoBetaFound
from flashbeta.evaluate import Case, score
from flashbeta.solver import solve

# Each weight is tried at these multiples of its current value. The range is wide because the
# score is flat between the points where a predicted sequence changes.
SCALES = (0.1, 0.25, 0.5, 0.75, 1.5, 2.0, 4.0, 10.0)
FROM_ZERO = (0.25, 0.5, 1.0)  # and at these values when it is currently zero
MIN_GAIN = 1e-6


def mean_similarity(cases: Sequence[Case], climber: Climber, weights: CostWeights) -> float:
    """Average hands-and-holds similarity. A problem the solver cannot answer scores zero."""
    if not cases:
        return 0.0
    total = 0.0
    for case in cases:
        try:
            predicted = solve(case.problem, climber, weights).moves
        except NoBetaFound:
            continue
        total += score(case.problem, predicted, case.truth).hands_and_holds
    return total / len(cases)


def _trial_score(job: tuple[Sequence[Case], Climber, CostWeights]) -> float:
    return mean_similarity(*job)


def _neighbours(weights: CostWeights) -> list[CostWeights]:
    """Every set of weights that differs from this one in a single weight."""
    trials = []
    for weight in fields(CostWeights):
        current = getattr(weights, weight.name)
        options = [current * scale for scale in SCALES] if current > 0 else list(FROM_ZERO)
        trials += [replace(weights, **{weight.name: value}) for value in options]
    return trials


def fit(
    cases: Sequence[Case],
    climber: Climber,
    start: CostWeights | None = None,
    steps: int = 12,
    workers: int = 1,
) -> tuple[CostWeights, float]:
    """Steepest ascent: at each step make the single one-weight change that scores highest.

    The score is a step function of the weights (it changes only when a predicted sequence
    changes), so gradient methods do not apply. Starts from the hand-picked weights unless given
    `start`. Returns the weights and their score.
    """
    weights = start or HAND_PICKED
    best = mean_similarity(cases, climber, weights)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for _ in range(steps):
            trials = _neighbours(weights)
            jobs = [(cases, climber, trial) for trial in trials]
            scores = list(pool.map(_trial_score, jobs)) if pool else [_trial_score(j) for j in jobs]
            top = max(range(len(trials)), key=lambda index: scores[index])
            if scores[top] <= best + MIN_GAIN:
                break
            weights, best = trials[top], scores[top]
    finally:
        if pool:
            pool.shutdown()
    return weights, best


@dataclass(frozen=True)
class Fold:
    """One held-out fold: scores on problems the fit never saw."""

    held_out: int
    default_score: float
    fitted_score: float
    train_score: float
    weights: CostWeights = field(default_factory=CostWeights)
    cases: tuple[Case, ...] = ()


def split_folds(cases: Sequence[Case], folds: int, seed: int = 0) -> list[list[Case]]:
    """Folds by problem, so two recordings of one problem never straddle train and test."""
    keys = sorted({case.key for case in cases})
    random.Random(seed).shuffle(keys)
    fold_of = {key: index % folds for index, key in enumerate(keys)}
    groups: list[list[Case]] = [[] for _ in range(folds)]
    for case in cases:
        groups[fold_of[case.key]].append(case)
    return groups


def cross_validate(
    cases: Sequence[Case],
    climber: Climber,
    start: CostWeights | None = None,
    folds: int = 5,
    seed: int = 0,
    workers: int = 1,
) -> list[Fold]:
    """Fit on all folds but one and score on the one left out, for each fold in turn.

    Each fit starts from the hand-picked weights unless given `start`. Never start from the
    fitted defaults: they were fitted on every recorded ascent, held-out ones included.
    """
    start = start or HAND_PICKED
    groups = split_folds(cases, folds, seed)
    results = []
    for index, held_out in enumerate(groups):
        train = [case for other, group in enumerate(groups) if other != index for case in group]
        fitted, train_score = fit(train, climber, start, workers=workers)
        results.append(
            Fold(
                held_out=len(held_out),
                default_score=mean_similarity(held_out, climber, start),
                fitted_score=mean_similarity(held_out, climber, fitted),
                train_score=train_score,
                weights=fitted,
                cases=tuple(held_out),
            )
        )
    return results


def held_out_predictions(folds: Sequence[Fold], climber: Climber) -> dict[str, tuple[Move, ...]]:
    """For every case, the beta predicted by weights that were fitted without that case.

    Keyed by the case's source, which is unique per recording.
    """
    predictions: dict[str, tuple[Move, ...]] = {}
    for fold in folds:
        for case in fold.cases:
            try:
                predictions[case.source] = solve(case.problem, climber, fold.weights).moves
            except NoBetaFound:
                continue
    return predictions


def weighted_mean(folds: Sequence[Fold], attribute: str) -> float:
    total = sum(fold.held_out for fold in folds)
    return sum(getattr(fold, attribute) * fold.held_out for fold in folds) / total if total else 0.0


def weights_to_dict(weights: CostWeights) -> dict[str, float]:
    return {name: round(value, 4) for name, value in asdict(weights).items()}
