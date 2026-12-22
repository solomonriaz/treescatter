"""Places trees and plants on endless terrain by rules of height, slope and space, so that every tile agrees with
its neighbours.

A whole world cannot be planted at once. It is planted tile by tile when the player comes near, and a tile must not
depend on whether its neighbours were made before it. So every possible place for a plant is a fixed function of
the seed and of its position. Whether a plant grows there depends only on places nearby: a place wins when it has
the highest number among the free places within the radius of its kind, in a few rounds. The result for a tile
is the same however the world is cut into tiles.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

U64 = np.uint64


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64: every bit of the result depends on every bit of x."""
    x = x + U64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> U64(30))) * U64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U64(27))) * U64(0x94D049BB133111EB)
    return x ^ (x >> U64(31))


def _hash(*parts: np.ndarray | int) -> np.ndarray:
    shape = np.broadcast(*[np.asarray(p) for p in parts]).shape
    value = np.zeros(
        shape or (1,), dtype=U64
    )  # never a single number, whose wrapping numpy warns about
    for part in parts:
        value = _mix(value ^ np.asarray(part, dtype=np.int64).view(U64))
    return value.reshape(shape)


def _unit(h: np.ndarray) -> np.ndarray:
    """A number from 0 to 1 from the top 53 bits."""
    return (h >> U64(11)).astype(np.float64) * 2.0**-53


@dataclass(frozen=True)
class Terrain:
    """Hills from value noise in several octaves. Height in meters, a fixed function of x and y."""

    seed: int = 0
    scale: float = 600.0  # meters between the largest hills
    relief: float = 160.0  # meters from the lowest to the highest point, about
    octaves: int = 5

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        total = np.zeros(np.broadcast(x, y).shape)
        for octave in range(self.octaves):
            spacing = self.scale / 2**octave
            total += 0.5**octave * _noise(self.seed * 101 + octave, x / spacing, y / spacing)
        return self.relief * total / (2 - 2 ** (1 - self.octaves))

    def slope(self, x: np.ndarray, y: np.ndarray, step: float = 0.5) -> np.ndarray:
        """Degrees, from the change of height over `step` meters."""
        dx = (self.height(x + step, y) - self.height(x - step, y)) / (2 * step)
        dy = (self.height(x, y + step) - self.height(x, y - step)) / (2 * step)
        return np.degrees(np.arctan(np.hypot(dx, dy)))


def _noise(seed: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - i, y - j
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

    def corner(di: int, dj: int) -> np.ndarray:
        return _unit(_hash(seed, i + di, j + dj))

    low = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx
    high = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx
    return low + (high - low) * sy


@dataclass(frozen=True)
class Species:
    """A kind of plant. No two of a kind stand closer than `radius`, and none stands closer than `keep_away` to a
    plant of an earlier kind. It grows only between `lowest` and `highest` meters and on slopes up to `steepest`
    degrees, and only on the share `chance` of the free places."""

    name: str
    radius: float
    keep_away: float = 0.0
    lowest: float = -math.inf
    highest: float = math.inf
    steepest: float = 90.0
    chance: float = 1.0


class Plants(NamedTuple):
    """The plants of one kind in a tile: positions, height of the ground, a size from 0.8 to 1.2 and a turn in
    degrees, all fixed by the seed."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    size: np.ndarray
    turn: np.ndarray


FOREST = (
    Species("pine", radius=6.0, highest=120, steepest=32),
    Species("birch", radius=4.0, keep_away=3.0, highest=90, steepest=25, chance=0.7),
    Species("bush", radius=2.0, keep_away=1.5, highest=140, steepest=40),
)


class World:
    """Plants on a terrain. `tile` gives the plants of one rectangle, the same as in any other cut of the world.
    More `rounds` fill the gaps better, and need a wider margin around a tile. `fill` is the number of places to
    try along the radius of a kind, so `fill` squared in each square of the radius: more places leave fewer
    gaps, and take longer."""

    def __init__(self, seed: int = 0, species: tuple[Species, ...] = FOREST, terrain: Terrain | None = None, rounds: int = 4, fill: int = 2) -> None:  # fmt: skip
        self.seed, self.species, self.rounds, self.fill = seed, species, rounds, fill
        self.terrain = terrain or Terrain(seed)

    def margin(self, kind: int) -> float:
        """How far the places that decide about a tile can lie outside of it, for a kind and all before it."""
        own = (2 * self.rounds + 1) * self.species[kind].radius
        if kind == 0:
            return own
        return own + self.species[kind].keep_away + self.margin(kind - 1)

    def tile(self, x0: float, y0: float, x1: float, y1: float) -> dict[str, Plants]:
        """The plants with x0 <= x < x1 and y0 <= y < y1."""
        found = self._kinds((x0, y0, x1, y1), len(self.species) - 1)
        result = {}
        for kind, (points, h) in enumerate(found):
            inside = (points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)  # fmt: skip
            points, h = points[inside], h[inside]
            order = np.lexsort((points[:, 1], points[:, 0]))
            points, h = points[order], h[order]
            z = self.terrain.height(points[:, 0], points[:, 1])
            size = 0.8 + 0.4 * _unit(_mix(h ^ U64(1)))
            turn = 360 * _unit(_mix(h ^ U64(2)))
            result[self.species[kind].name] = Plants(points[:, 0], points[:, 1], z, size, turn)
        return result

    def _kinds(self, rect: tuple[float, float, float, float], last: int) -> list[tuple[np.ndarray, np.ndarray]]:  # fmt: skip
        """The plants of kinds 0 to `last` in a rectangle, each exact. Earlier kinds are made for a larger one."""
        x0, y0, x1, y1 = rect
        kind = self.species[last]
        grow = (2 * self.rounds + 1) * kind.radius
        before = []
        if last:
            wider = grow + kind.keep_away
            before = self._kinds((x0 - wider, y0 - wider, x1 + wider, y1 + wider), last - 1)
        points, h = self._candidates(last, (x0 - grow, y0 - grow, x1 + grow, y1 + grow))
        free = np.ones(len(points), dtype=bool)
        for other, _ in before:
            if kind.keep_away > 0 and len(other):
                free &= ~_near(points, other, kind.keep_away)
        won = _thin(points[free], h[free], kind.radius, self.rounds)
        return [*before, (points[free][won], h[free][won])]

    def _candidates(self, kind: int, rect: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """All places where a plant of this kind could stand in a rectangle: one in each cell of a grid, each with
        a fixed number that decides between neighbours. Places that the rules forbid are left out."""
        species = self.species[kind]
        cell = species.radius / self.fill
        x0, y0, x1, y1 = rect
        i = np.arange(math.floor(x0 / cell), math.floor(x1 / cell) + 1)
        j = np.arange(math.floor(y0 / cell), math.floor(y1 / cell) + 1)
        ii, jj = (a.ravel() for a in np.meshgrid(i, j, indexing="ij"))
        h = _hash(self.seed, kind, ii, jj)
        x = (ii + _unit(_mix(h ^ U64(3)))) * cell
        y = (jj + _unit(_mix(h ^ U64(4)))) * cell
        keep = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        keep &= _unit(_mix(h ^ U64(5))) < species.chance
        x, y, h = x[keep], y[keep], h[keep]
        if len(x) and (
            species.lowest > -math.inf or species.highest < math.inf or species.steepest < 90
        ):
            z = self.terrain.height(x, y)
            ok = (z >= species.lowest) & (z <= species.highest) & (self.terrain.slope(x, y) <= species.steepest)  # fmt: skip
            x, y, h = x[ok], y[ok], h[ok]
        return np.column_stack([x, y]), h


def _pairs(a: np.ndarray, b: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """All pairs (i, j) with a[i] and b[j] closer than `radius`, from a grid of cells of that size."""
    if not len(a) or not len(b):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    cell = np.floor(b / radius).astype(np.int64)
    key = (cell[:, 0] << 32) + cell[:, 1]
    order = np.argsort(key, kind="stable")
    keys = key[order]
    home = np.floor(a / radius).astype(np.int64)
    found_i, found_j = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            target = ((home[:, 0] + dx) << 32) + home[:, 1] + dy
            lo, hi = np.searchsorted(keys, target), np.searchsorted(keys, target, side="right")
            counts = hi - lo
            i = np.repeat(np.arange(len(a)), counts)
            j = order[np.repeat(lo, counts) + np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)]  # fmt: skip
            close = np.sum((a[i] - b[j]) ** 2, axis=1) < radius * radius
            found_i.append(i[close])
            found_j.append(j[close])
    return np.concatenate(found_i), np.concatenate(found_j)


def _near(points: np.ndarray, others: np.ndarray, radius: float) -> np.ndarray:
    """For each point, whether one of the others is closer than `radius`."""
    i, _ = _pairs(points, others, radius)
    near = np.zeros(len(points), dtype=bool)
    near[i] = True
    return near


def _thin(points: np.ndarray, number: np.ndarray, radius: float, rounds: int) -> np.ndarray:
    """Which places win. In each round, a free place wins if its number is higher than the numbers of all free
    places closer than `radius`. Winners and their neighbours are no longer free."""
    i, j = _pairs(points, points, radius)
    other = i != j
    i, j = i[other], j[other]
    free = np.ones(len(points), dtype=bool)
    won = np.zeros(len(points), dtype=bool)
    for _ in range(rounds):
        best = np.zeros(len(points), dtype=U64)
        np.maximum.at(best, i, np.where(free[j], number[j], U64(0)))
        now = free & (number > best)
        won |= now
        taken = np.zeros(len(points), dtype=bool)
        taken[i[now[j]]] = True
        free &= ~now & ~taken
        if not free.any():
            break
    return won


def bridson(
    width: float, height: float, radius: float, seed: int = 0, tries: int = 30
) -> np.ndarray:
    """Poisson disk sampling by Bridson (2007): grow from random points, as tightly as tries allow. For one
    rectangle only, with no regard to its neighbours."""
    rng = random.Random(seed)
    cell = radius / math.sqrt(2)
    columns, rows = int(width / cell) + 1, int(height / cell) + 1
    grid: list[int] = [-1] * (columns * rows)
    points = [(rng.uniform(0, width), rng.uniform(0, height))]
    grid[int(points[0][1] / cell) * columns + int(points[0][0] / cell)] = 0
    active = [0]
    while active:
        k = rng.randrange(len(active))
        px, py = points[active[k]]
        for _ in range(tries):
            angle, distance = rng.uniform(0, 2 * math.pi), rng.uniform(radius, 2 * radius)
            x, y = px + distance * math.cos(angle), py + distance * math.sin(angle)
            if not (0 <= x < width and 0 <= y < height):
                continue
            cx, cy = int(x / cell), int(y / cell)
            if all(
                grid[ny * columns + nx] < 0
                or math.dist(points[grid[ny * columns + nx]], (x, y)) >= radius
                for nx in range(max(cx - 2, 0), min(cx + 3, columns))
                for ny in range(max(cy - 2, 0), min(cy + 3, rows))
            ):
                grid[cy * columns + cx] = len(points)
                active.append(len(points))
                points.append((x, y))
                break
        else:
            active[k] = active[-1]
            active.pop()
    return np.array(points)


def evenness(points: np.ndarray, area: tuple[float, float, float, float], border: float) -> float:
    """The index of Clark and Evans (1954): the mean distance to the nearest neighbour, divided by what random
    points of the same density would have. 1 is random, above 1 is more even, a hexagonal grid is 2.15. Points
    within `border` of the edge are not measured, but count as neighbours."""
    x0, y0, x1, y1 = area
    density = len(points) / ((x1 - x0) * (y1 - y0))
    inner = (points[:, 0] >= x0 + border) & (points[:, 0] < x1 - border) & (points[:, 1] >= y0 + border) & (points[:, 1] < y1 - border)  # fmt: skip
    measured = points[inner]
    nearest = np.full(len(measured), np.inf)
    i, j = _pairs(measured, points, 3 / math.sqrt(density))
    keep = j != np.nonzero(inner)[0][i]
    np.minimum.at(nearest, i[keep], np.hypot(*(measured[i[keep]] - points[j[keep]]).T))
    return float(np.mean(nearest) / (0.5 / math.sqrt(density)))
