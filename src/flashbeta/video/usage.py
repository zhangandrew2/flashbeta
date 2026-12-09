"""Turn tracked hand positions into the order holds were used.

A hand has used a hold when it stays within reach of that hold for long enough. A hand that
only passes a hold on its way somewhere else does not dwell, so it is not counted.

Positions and holds only need to share a coordinate space: wall centimetres after a
homography, or raw pixels when hold positions are annotated in the image.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from flashbeta.beta import Hand, Move
from flashbeta.board import Point

Sample = tuple[float, Point | None]  # time in seconds, position (None when not detected)


@dataclass(frozen=True)
class UsageSettings:
    """Thresholds for calling a contact. Distances are in the same unit as the positions."""

    radius: float = 14.0  # a hand this close to a hold's centre may be holding it
    dwell_s: float = 0.3  # and has to stay that close for this long
    gap_s: float = 0.2  # a dropout shorter than this does not end a contact
    quick_dwell_s: float = 0.12  # dwell for holds a climber only needs to touch, like the finish
    switch_margin: float = 3.0  # a hand on one hold moves to a neighbour only if this much nearer


@dataclass(frozen=True)
class Contact:
    """One hand on one hold from start_s to end_s."""

    hold: str
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class ExtractedBeta:
    """What the video shows: where each hand started and the moves that followed."""

    left_start: str | None
    right_start: str | None
    moves: tuple[Move, ...]


def nearest_hold(
    position: Point,
    holds: Mapping[str, Point],
    radius: float,
    current: str | None = None,
    switch_margin: float = 0.0,
) -> str | None:
    """The hold closest to `position`, if any is within `radius`.

    With `current`, the hand stays on that hold while it is still within the radius, unless
    another hold is nearer by more than `switch_margin`. Holds on a board are close together,
    and a tracked hand sitting between two would otherwise flicker from one to the other.
    """
    best: tuple[float, str] | None = None
    for name, centre in holds.items():
        distance = position.distance_to(centre)
        if distance <= radius and (best is None or distance < best[0]):
            best = (distance, name)
    if best is None:
        return None
    if current is not None and current in holds and current != best[1]:
        staying = position.distance_to(holds[current])
        if staying <= radius and staying - best[0] <= switch_margin:
            return current
    return best[1]


def detect_contacts(
    samples: Sequence[Sample],
    holds: Mapping[str, Point],
    settings: UsageSettings | None = None,
    quick: frozenset[str] = frozenset(),
) -> list[Contact]:
    """Every dwell of one hand on a hold, in time order. Repeats on the same hold are merged.

    Holds named in `quick` count after a much shorter dwell: a climber often drops off the
    moment the finish hold is held.
    """
    settings = settings or UsageSettings()
    runs: list[Contact] = []
    for time_s, position in samples:
        if position is None:
            continue
        last = runs[-1] if runs else None
        recent = last.hold if last and time_s - last.end_s <= settings.gap_s else None
        hold = nearest_hold(position, holds, settings.radius, recent, settings.switch_margin)
        if hold is None:
            continue
        if last and last.hold == hold and time_s - last.end_s <= settings.gap_s:
            runs[-1] = Contact(hold, last.start_s, time_s)
        else:
            runs.append(Contact(hold, time_s, time_s))
    contacts: list[Contact] = []
    for run in runs:
        needed = settings.quick_dwell_s if run.hold in quick else settings.dwell_s
        if run.duration_s < needed:
            continue
        if contacts and contacts[-1].hold == run.hold:
            contacts[-1] = Contact(run.hold, contacts[-1].start_s, run.end_s)
        else:
            contacts.append(run)
    return contacts


def extract_beta(
    tracks: Mapping[Hand, Sequence[Sample]],
    holds: Mapping[str, Point],
    settings: UsageSettings | None = None,
) -> ExtractedBeta:
    """Merge both hands' contacts into one sequence. Each hand's first contact is its start."""
    starts: dict[Hand, str | None] = {Hand.LEFT: None, Hand.RIGHT: None}
    timed: list[tuple[float, int, Move]] = []
    for order, hand in enumerate((Hand.LEFT, Hand.RIGHT)):
        contacts = detect_contacts(tracks.get(hand, ()), holds, settings)
        if not contacts:
            continue
        starts[hand] = contacts[0].hold
        timed += [(contact.start_s, order, Move(hand, contact.hold)) for contact in contacts[1:]]
    timed.sort(key=lambda item: (item[0], item[1]))
    return ExtractedBeta(
        left_start=starts[Hand.LEFT],
        right_start=starts[Hand.RIGHT],
        moves=tuple(move for _, _, move in timed),
    )
