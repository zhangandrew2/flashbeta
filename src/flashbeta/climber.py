"""The climber's body, reduced to the measurements the solver uses."""

from __future__ import annotations

from dataclasses import dataclass

from flashbeta.errors import InvalidProblem

# Arm span is measured fingertip to fingertip, but a hold is gripped in the palm or fingers
# with the shoulders loaded, so two held holds cannot be a full span apart.
# 0.9 is a starting assumption, to be calibrated against filmed climbs.
HAND_DISTANCE_FRACTION = 0.9


@dataclass(frozen=True)
class Climber:
    """Height and arm span in centimetres. Span defaults to height (a neutral ape index)."""

    height_cm: float
    span_cm: float | None = None

    def __post_init__(self) -> None:
        if self.height_cm <= 0:
            raise InvalidProblem("Height must be a positive number of centimetres.")
        if self.span_cm is None:
            object.__setattr__(self, "span_cm", self.height_cm)
        elif self.span_cm <= 0:
            raise InvalidProblem("Arm span must be a positive number of centimetres.")

    @property
    def max_hand_distance_cm(self) -> float:
        """The furthest apart two holds can be while the climber holds both."""
        return (self.span_cm or self.height_cm) * HAND_DISTANCE_FRACTION
