"""Map image pixels onto the wall plane.

A fixed camera sees a flat wall through a homography: a 3x3 matrix that carries pixel
coordinates to wall centimetres. Four known points fix it; more are fitted by least squares.
It is only valid for things on the wall plane, which is where a hand is when it holds a hold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from flashbeta.board import Point
from flashbeta.errors import InvalidProblem


def _normalise(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shift and scale points to zero mean and unit spread, which keeps the fit well conditioned."""
    centre = points.mean(axis=0)
    spread = np.sqrt(((points - centre) ** 2).sum(axis=1)).mean()
    if spread < 1e-9:
        raise InvalidProblem("The reference points are all in the same place.")
    scale = np.sqrt(2) / spread
    transform = np.array(
        [[scale, 0, -scale * centre[0]], [0, scale, -scale * centre[1]], [0, 0, 1]]
    )
    return (points - centre) * scale, transform


@dataclass(frozen=True)
class Homography:
    """A pixel-to-wall mapping."""

    matrix: tuple[tuple[float, float, float], ...]

    def apply(self, point: Point) -> Point:
        m = self.matrix
        w = m[2][0] * point.x + m[2][1] * point.y + m[2][2]
        if abs(w) < 1e-12:
            raise InvalidProblem("A point maps to infinity; check the reference points.")
        return Point(
            (m[0][0] * point.x + m[0][1] * point.y + m[0][2]) / w,
            (m[1][0] * point.x + m[1][1] * point.y + m[1][2]) / w,
        )

    def inverse(self) -> Homography:
        return Homography(tuple(map(tuple, np.linalg.inv(np.array(self.matrix)).tolist())))


def fit_homography(pixels: Sequence[Point], wall: Sequence[Point]) -> Homography:
    """Fit the mapping from at least four pixel points to their known wall positions."""
    if len(pixels) != len(wall) or len(pixels) < 4:
        raise InvalidProblem("A camera mapping needs at least four matching reference points.")
    src, src_t = _normalise(np.array([[p.x, p.y] for p in pixels], dtype=float))
    dst, dst_t = _normalise(np.array([[p.x, p.y] for p in wall], dtype=float))
    rows = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, singular, vt = np.linalg.svd(np.array(rows))
    if singular[-2] < 1e-9:
        raise InvalidProblem(
            "The reference points lie on one line. Pick points that span the wall both ways."
        )
    matrix = np.linalg.inv(dst_t) @ vt[-1].reshape(3, 3) @ src_t
    matrix = matrix / matrix[2, 2]
    return Homography(tuple(map(tuple, matrix.tolist())))


def reprojection_error(
    homography: Homography, pixels: Sequence[Point], wall: Sequence[Point]
) -> float:
    """Mean distance, in wall units, between mapped pixel points and where they should land."""
    errors = [homography.apply(p).distance_to(w) for p, w in zip(pixels, wall, strict=True)]
    return sum(errors) / len(errors)
