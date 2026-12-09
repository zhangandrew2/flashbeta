import pytest

from flashbeta.calibrate import (
    cross_validate,
    fit,
    held_out_predictions,
    mean_similarity,
    split_folds,
    weighted_mean,
    weights_to_dict,
)
from flashbeta.climber import Climber
from flashbeta.costs import HAND_PICKED, CostWeights, weights_from_dict
from flashbeta.errors import InvalidProblem
from flashbeta.evaluate import Case
from flashbeta.problem import problem_from_dict
from flashbeta.solver import solve

CLIMBER = Climber(height_cm=175)
LADDERS = [
    ("G4", "H7", "H10", "H13", "H16"),
    ("D4", "C7", "C10", "C13", "C16"),
    ("F3", "G6", "G9", "G12", "G15"),
    ("E5", "D8", "D11", "D14", "D17"),
]


def ladder(holds):
    start, *mids, finish = holds
    items = [{"id": start, "role": "start"}, *({"id": h} for h in mids)]
    items.append({"id": finish, "role": "finish"})
    return problem_from_dict({"name": start, "board": "moonboard", "holds": items})


# Each has one hold far out to the side that is reachable but well off the direct line.
DETOURS = [
    ("F5", "A7", "F9", "F13"),
    ("F4", "K6", "F8", "F12"),
    ("E5", "A8", "E9", "E13"),
    ("G5", "K8", "G9", "G13"),
]


def cases_from(weights, layouts=LADDERS):
    """Cases whose 'truth' is what the solver itself produces under the given weights."""
    return [
        Case(str(i), ladder(holds), solve(ladder(holds), CLIMBER, weights).moves)
        for i, holds in enumerate(layouts)
    ]


ALTERNATING = CostWeights(bump=3.0, match=5.0)


def test_weights_that_generated_the_truth_score_perfectly():
    assert mean_similarity(cases_from(ALTERNATING), CLIMBER, ALTERNATING) == 1.0


def test_fit_recovers_behaviour_the_default_weights_do_not_have():
    # A climber who happily skips holds: the default weights use every hold instead.
    skipper = CostWeights(skip=0.1)
    cases = cases_from(skipper, DETOURS)
    before = mean_similarity(cases, CLIMBER, CostWeights())
    fitted, after = fit(cases, CLIMBER)
    assert before < 1.0
    assert after == pytest.approx(1.0)
    # More than one change of weights makes the detour not worth it, so only require a change.
    assert fitted != CostWeights()


def test_fit_never_makes_the_training_score_worse():
    cases = cases_from(CostWeights())
    _, after = fit(cases, CLIMBER, start=CostWeights())
    assert after == pytest.approx(1.0)


def test_folds_keep_recordings_of_one_problem_together():
    problem = ladder(LADDERS[0])
    cases = [Case("same", problem, ()), Case("same", problem, ()), Case("other", problem, ())]
    groups = split_folds(cases, folds=2)
    assert sorted(len(group) for group in groups) == [1, 2]
    assert any({case.key for case in group} == {"same"} for group in groups)


def test_cross_validation_scores_every_case_exactly_once_as_held_out():
    folds = cross_validate(cases_from(ALTERNATING), CLIMBER, folds=2)
    assert sum(fold.held_out for fold in folds) == len(LADDERS)
    assert 0.0 <= weighted_mean(folds, "fitted_score") <= 1.0


def test_an_unanswerable_problem_scores_zero_rather_than_crashing():
    far = problem_from_dict(
        {
            "name": "far",
            "board": "moonboard",
            "holds": [{"id": "A1", "role": "start"}, {"id": "K18", "role": "finish"}],
        }
    )
    assert mean_similarity([Case("far", far, ())], CLIMBER, CostWeights()) == 0.0


def test_weights_round_trip_and_reject_unknown_names():
    saved = weights_to_dict(ALTERNATING)
    assert weights_from_dict(saved) == ALTERNATING
    with pytest.raises(InvalidProblem, match="Unknown weight 'bumps'"):
        weights_from_dict({"bumps": 1.0})
    with pytest.raises(InvalidProblem, match="number"):
        weights_from_dict({"bump": "lots"})


def test_held_out_predictions_cover_each_recording_once():
    cases = [
        Case(case.key, case.problem, case.truth, source=f"video-{case.key}")
        for case in cases_from(ALTERNATING)
    ]
    folds = cross_validate(cases, CLIMBER, folds=2)
    predictions = held_out_predictions(folds, CLIMBER)
    assert sorted(predictions) == sorted(case.source for case in cases)
    assert all(fold.weights is not None for fold in folds)


def test_fits_start_from_the_hand_picked_weights_not_the_fitted_defaults():
    # The defaults were fitted on every recorded ascent; a held-out fit must not start there.
    cases = cases_from(ALTERNATING)
    assert fit(cases, CLIMBER, steps=0)[0] == HAND_PICKED
    assert CostWeights() != HAND_PICKED
    for fold in cross_validate(cases, CLIMBER, folds=2):
        assert fold.default_score == mean_similarity(list(fold.cases), CLIMBER, HAND_PICKED)
