"""How full and how even the plants are, what happens at the seams of tiles, and how fast a forest grows.
Writes results.json."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from treescatter import FOREST, Species, World, _pairs, bridson, evenness

TREE = (Species("tree", radius=4.0),)
SIDE = 256.0


def rounds(k):
    """One kind of plant on flat ground, with k rounds."""
    world = World(seed=1, species=TREE, rounds=k)
    begin = time.perf_counter()
    p = world.tile(0, 0, SIDE, SIDE)["tree"]
    seconds = time.perf_counter() - begin
    points = np.column_stack([p.x, p.y])
    return {
        "plants per hectare": round(len(points) / (SIDE * SIDE / 1e4), 1),
        "evenness": round(evenness(points, (0, 0, SIDE, SIDE), 12), 3),
        "margin in m": world.margin(0),
        "ms per hectare": round(1000 * seconds / (SIDE * SIDE / 1e4), 1),
    }


def fill(places):
    """More places to try: fewer gaps, more time."""
    world = World(seed=1, species=TREE, rounds=6, fill=places)
    begin = time.perf_counter()
    p = world.tile(0, 0, SIDE, SIDE)["tree"]
    seconds = time.perf_counter() - begin
    points = np.column_stack([p.x, p.y])
    return {
        "plants per hectare": round(len(points) / (SIDE * SIDE / 1e4), 1),
        "evenness": round(evenness(points, (0, 0, SIDE, SIDE), 12), 3),
        "ms per hectare": round(1000 * seconds / (SIDE * SIDE / 1e4), 1),
    }


def bridson_row(_):
    begin = time.perf_counter()
    points = bridson(SIDE, SIDE, 4.0, seed=1)
    seconds = time.perf_counter() - begin
    return {
        "plants per hectare": round(len(points) / (SIDE * SIDE / 1e4), 1),
        "evenness": round(evenness(points, (0, 0, SIDE, SIDE), 12), 3),
        "ms per hectare": round(1000 * seconds / (SIDE * SIDE / 1e4), 1),
    }


def seams(_):
    """16 tiles of 64 m. Each tile alone with Bridson's method, against tiles of treescatter."""
    tiles = [(x, y) for x in range(0, 256, 64) for y in range(0, 256, 64)]
    alone = np.concatenate(
        [bridson(64, 64, 4.0, seed=i) + (x, y) for i, (x, y) in enumerate(tiles)]
    )
    world = World(seed=1, species=TREE)
    mine = np.concatenate(
        [
            np.column_stack([(p := world.tile(x, y, x + 64, y + 64)["tree"]).x, p.y])
            for x, y in tiles
        ]
    )
    one = world.tile(0, 0, 256, 256)["tree"]

    def too_close(points):
        i, j = _pairs(points, points, 4.0)
        return int(np.sum(i < j))

    return {
        "pairs closer than the radius": {
            "Bridson, each tile alone": too_close(alone),
            "treescatter": too_close(mine),
        },
        "treescatter tiles equal one big tile": bool(
            np.array_equal(np.sort(mine, axis=0), np.sort(np.column_stack([one.x, one.y]), axis=0))
        ),
    }


def forest(_):
    """The three kinds of FOREST on a square kilometer, in 64 tiles of 125 m."""
    world = World(seed=7)
    counts = {s.name: 0 for s in FOREST}
    begin = time.perf_counter()
    for x in range(0, 1000, 125):
        for y in range(0, 1000, 125):
            for name, p in world.tile(x, y, x + 125, y + 125).items():
                counts[name] += len(p.x)
    return {
        "plants": counts,
        "seconds for a square kilometer": round(time.perf_counter() - begin, 1),
        "margins in m": [round(world.margin(k), 1) for k in range(len(FOREST))],
    }


def tiles(size):
    """The same 256 m square in tiles of another size."""
    world = World(seed=7)
    begin = time.perf_counter()
    for x in np.arange(0, 256, size):
        for y in np.arange(0, 256, size):
            world.tile(x, y, x + size, y + size)
    return round((time.perf_counter() - begin) / (256 * 256 / 1e6), 1)


def picture():
    """seams.svg: four tiles of 64 m, made one at a time. Left each with Bridson's method alone, right with
    treescatter. Plants that stand too close are red."""
    scale, gap = 3.0, 30
    parts = []
    for side, name in enumerate(("Each tile alone (Bridson)", "treescatter")):
        left = 10 + side * (128 * scale + gap)
        if side == 0:
            points = np.concatenate(
                [
                    bridson(64, 64, 4.0, seed=i) + (x, y)
                    for i, (x, y) in enumerate([(0, 0), (64, 0), (0, 64), (64, 64)])
                ]
            )
        else:
            world = World(seed=1, species=TREE)
            points = np.concatenate(
                [
                    np.column_stack([(p := world.tile(x, y, x + 64, y + 64)["tree"]).x, p.y])
                    for x in (0, 64)
                    for y in (0, 64)
                ]
            )
        i, j = _pairs(points, points, 4.0)
        close = set(i[i != j].tolist())
        parts.append(
            f'<text x="{left + 64 * scale}" y="20" text-anchor="middle" font-family="sans-serif" font-size="15">{name}</text>'
        )
        parts.append(
            f'<rect x="{left}" y="30" width="{128 * scale}" height="{128 * scale}" fill="#f4f1e8"/>'
        )
        for k, (x, y) in enumerate(points):
            color = "#c62828" if k in close else "#2e7d32"
            parts.append(
                f'<circle cx="{left + x * scale:.1f}" cy="{30 + y * scale:.1f}" r="{2 * scale:.1f}" fill="{color}" fill-opacity="0.75"/>'
            )
        for c in (64,):
            parts.append(
                f'<line x1="{left + c * scale}" y1="30" x2="{left + c * scale}" y2="{30 + 128 * scale}" stroke="#555" stroke-dasharray="6 4"/>'
            )
            parts.append(
                f'<line x1="{left}" y1="{30 + c * scale}" x2="{left + 128 * scale}" y2="{30 + c * scale}" stroke="#555" stroke-dasharray="6 4"/>'
            )
    width, height = 2 * 128 * scale + gap + 20, 128 * scale + 45
    Path("seams.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        + "".join(parts)
        + "</svg>"
    )


def main():
    """One part after the other, so that the times are not shared with other processes."""
    sizes = [32, 64, 128, 256]
    results = {
        "rounds": {k: rounds(k) for k in range(1, 7)},
        "fill": {k: fill(k) for k in (2, 3, 4)},
        "bridson": bridson_row(0),
        "seams": seams(0),
        "forest": forest(0),
        "seconds per square kilometer by tile size": {size: tiles(size) for size in sizes},
    }
    picture()
    Path("results.json").write_text(json.dumps(results, indent=1))
    json.dump(results, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
