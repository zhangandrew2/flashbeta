"""Errors whose messages are written for the person running the tool."""


class FlashbetaError(Exception):
    """Base class: the message is safe to show as-is."""


class InvalidProblem(FlashbetaError):
    """The problem, climber or beta file is malformed."""


class NoBetaFound(FlashbetaError):
    """No sequence of moves gets this climber from the start holds to the finish."""
