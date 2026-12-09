"""Draw a problem, and optionally a beta on top of it, as an SVG diagram."""

from __future__ import annotations

from xml.sax.saxutils import escape

from flashbeta.beta import Beta, Hand
from flashbeta.board import MOONBOARD_COLUMNS, MOONBOARD_ROWS, MOONBOARD_SPACING_CM, Point
from flashbeta.problem import Problem, Role

SCALE = 2.2  # pixels per centimetre
MARGIN_CM = 28.0
HOLD_RADIUS_CM = 8.0
ROLE_COLOURS = {
    Role.START: "#2e9d5b",
    Role.HAND: "#3b6fd4",
    Role.FINISH: "#d64545",
    Role.FOOT: "#c9a227",
}
HAND_COLOURS = {Hand.LEFT: "#7b3fe4", Hand.RIGHT: "#e4572e"}


class _Canvas:
    """Maps wall centimetres (y up) to SVG pixels (y down)."""

    def __init__(self, low: Point, high: Point):
        self.low = low
        self.high = high
        self.width = (high.x - low.x + 2 * MARGIN_CM) * SCALE
        self.height = (high.y - low.y + 2 * MARGIN_CM) * SCALE

    def at(self, point: Point) -> tuple[float, float]:
        x = (point.x - self.low.x + MARGIN_CM) * SCALE
        y = (self.high.y - point.y + MARGIN_CM) * SCALE
        return round(x, 1), round(y, 1)


def _bounds(problem: Problem) -> tuple[Point, Point]:
    xs = [hold.position.x for hold in problem.holds]
    ys = [hold.position.y for hold in problem.holds]
    if problem.board == "moonboard":
        xs += [0.0, (len(MOONBOARD_COLUMNS) - 1) * MOONBOARD_SPACING_CM]
        ys += [0.0, (MOONBOARD_ROWS - 1) * MOONBOARD_SPACING_CM]
    if problem.kickboard_y_cm is not None:
        ys.append(problem.kickboard_y_cm)
    return Point(min(xs), min(ys)), Point(max(xs), max(ys))


def _moonboard_grid(canvas: _Canvas) -> list[str]:
    parts = []
    for column, letter in enumerate(MOONBOARD_COLUMNS):
        x, y = canvas.at(Point(column * MOONBOARD_SPACING_CM, -MARGIN_CM * 0.75 + canvas.low.y))
        parts.append(f'<text x="{x}" y="{y}" class="axis">{letter}</text>')
        for row in range(MOONBOARD_ROWS):
            cx, cy = canvas.at(Point(column * MOONBOARD_SPACING_CM, row * MOONBOARD_SPACING_CM))
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="2" class="nut"/>')
    for row in range(MOONBOARD_ROWS):
        x, y = canvas.at(Point(canvas.low.x - MARGIN_CM * 0.7, row * MOONBOARD_SPACING_CM))
        parts.append(f'<text x="{x}" y="{y + 4}" class="axis">{row + 1}</text>')
    return parts


def _holds(problem: Problem, canvas: _Canvas) -> list[str]:
    parts = []
    radius = round(HOLD_RADIUS_CM * SCALE, 1)
    for hold in problem.holds:
        cx, cy = canvas.at(hold.position)
        colour = ROLE_COLOURS[hold.role]
        parts.append(
            f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{colour}" fill-opacity="0.12" '
            f'stroke="{colour}" stroke-width="3"><title>{escape(hold.id)} ({hold.role.value})'
            "</title></circle>"
        )
    return parts


def _hand_paths(problem: Problem, beta: Beta, canvas: _Canvas) -> list[str]:
    positions = {hold.id: hold.position for hold in problem.holds}
    trail = {Hand.LEFT: [beta.left_start], Hand.RIGHT: [beta.right_start]}
    for move in beta.moves:
        trail[move.hand].append(move.hold)
    parts = []
    for hand, holds in trail.items():
        if len(holds) < 2:
            continue
        points = " ".join("{},{}".format(*canvas.at(positions[hold])) for hold in holds)
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{HAND_COLOURS[hand]}" '
            'stroke-width="2.5" stroke-dasharray="7 6" stroke-opacity="0.75"/>'
        )
    return parts


def _move_labels(problem: Problem, beta: Beta, canvas: _Canvas) -> list[str]:
    positions = {hold.id: hold.position for hold in problem.holds}
    seen: dict[str, int] = {}
    parts = []
    offset = (HOLD_RADIUS_CM + 5.0) * SCALE
    for number, move in enumerate(beta.moves, start=1):
        cx, cy = canvas.at(positions[move.hold])
        nth = seen.get(move.hold, 0)
        seen[move.hold] = nth + 1
        side = 1 if move.hand is Hand.RIGHT else -1
        lx, ly = round(cx + side * offset, 1), round(cy + nth * 24, 1)
        parts.append(
            f'<g class="move"><circle cx="{lx}" cy="{ly}" r="11" fill="{HAND_COLOURS[move.hand]}"/>'
            f'<text x="{lx}" y="{ly + 4}" class="num">{number}</text></g>'
        )
    return parts


def _legend(canvas: _Canvas, title: str, with_beta: bool) -> list[str]:
    parts = [f'<text x="{MARGIN_CM * SCALE * 0.4}" y="20" class="title">{escape(title)}</text>']
    if with_beta:
        y = canvas.height - 10
        for i, (hand, label) in enumerate(((Hand.LEFT, "left hand"), (Hand.RIGHT, "right hand"))):
            x = MARGIN_CM * SCALE * 0.4 + i * 110
            parts.append(f'<circle cx="{x + 6}" cy="{y - 4}" r="6" fill="{HAND_COLOURS[hand]}"/>')
            parts.append(f'<text x="{x + 17}" y="{y}" class="key">{label}</text>')
    return parts


_STYLE = (
    "<style>"
    "text{font-family:system-ui,-apple-system,Helvetica,Arial,sans-serif}"
    ".axis{font-size:11px;fill:#8a8f98;text-anchor:middle}"
    ".nut{fill:#c4c8cf}"
    ".num{font-size:12px;font-weight:700;fill:#fff;text-anchor:middle}"
    ".title{font-size:13px;font-weight:600;fill:#30343b}"
    ".key{font-size:11px;fill:#30343b}"
    "</style>"
)


def render_svg(problem: Problem, beta: Beta | None = None, *, title: str | None = None) -> str:
    """An SVG of the wall with holds ringed by role and, if given, the beta numbered on top."""
    canvas = _Canvas(*_bounds(problem))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas.width:.0f} '
        f'{canvas.height:.0f}" width="{canvas.width:.0f}" height="{canvas.height:.0f}">',
        _STYLE,
        f'<rect width="{canvas.width:.0f}" height="{canvas.height:.0f}" fill="#f7f5f0"/>',
    ]
    if problem.board == "moonboard":
        parts += _moonboard_grid(canvas)
    if problem.kickboard_y_cm is not None:
        x1, y = canvas.at(Point(canvas.low.x, problem.kickboard_y_cm))
        x2, _ = canvas.at(Point(canvas.high.x, problem.kickboard_y_cm))
        parts.append(
            f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="#b9a98a" stroke-width="5"/>'
        )
    parts += _holds(problem, canvas)
    if beta is not None:
        parts += _hand_paths(problem, beta, canvas)
        parts += _move_labels(problem, beta, canvas)
    parts += _legend(canvas, title if title is not None else problem.name, beta is not None)
    parts.append("</svg>")
    return "\n".join(parts)
