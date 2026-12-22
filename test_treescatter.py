import itertools
import math
import random

import numpy as np
import pytest

from treescatter import FOREST, Species, Terrain, World, _pairs, _thin, bridson, evenness


def plants(world, x0, y0, x1, y1, cuts):
    """The plants of a rectangle, made in `cuts` x `cuts` tiles of random sizes."""
    rng = random.Random(cuts)
    xs = sorted([x0, x1, *[rng.uniform(x0, x1) for _ in range(cuts - 1)]])
    ys = sorted([y0, y1, *[rng.uniform(y0, y1) for _ in range(cuts - 1)]])
    found = {s.name: [] for s in world.species}
    for a, b in itertools.pairwise(xs):
        for c, d in itertools.pairwise(ys):
            for name, p in world.tile(a, c, b, d).items():
                found[name].append(np.column_stack([p.x, p.y]))
    return {k: in_order(np.concatenate(v)) for k, v in found.items()}


def in_order(points):
    return points[np.lexsort((points[:, 1], points[:, 0]))]


@pytest.mark.parametrize("seed", range(4))
def test_any_cut_gives_the_same_plants(seed):
    world = World(seed=seed, rounds=seed % 3 + 2)
    x0, y0 = -137.5 * seed, 91.0 * seed
    one = plants(world, x0, y0, x0 + 180, y0 + 150, 1)
    many = plants(world, x0, y0, x0 + 180, y0 + 150, 3 + seed)
    for name in one:
        assert len(one[name]) and np.array_equal(one[name], many[name]), name


def test_more_places_fill_more_gaps():
    flat = (Species("tree", radius=3.0),)
    few = World(seed=2, species=flat).tile(0, 0, 90, 90)["tree"]
    world = World(seed=2, species=flat, fill=3)
    more = world.tile(0, 0, 90, 90)["tree"]
    assert len(more.x) > len(few.x)
    halves = [world.tile(0, 0, 45, 90)["tree"], world.tile(45, 0, 90, 90)["tree"]]
    assert sorted(more.x.tolist()) == sorted(halves[0].x.tolist() + halves[1].x.tolist())


def test_distances_and_rules():
    world = World(seed=5)
    found = world.tile(0, 0, 300, 300)
    kinds = {s.name: s for s in FOREST}
    for name, p in found.items():
        points = np.column_stack([p.x, p.y])
        i, j = _pairs(points, points, kinds[name].radius)
        assert np.all(i == j), name  # nobody of the same kind too close
        species = kinds[name]
        assert np.all(p.z <= species.highest) and np.all(world.terrain.slope(p.x, p.y) <= species.steepest + 1e-9)  # fmt: skip
        assert np.all((p.size >= 0.8) & (p.size <= 1.2)) and np.all((p.turn >= 0) & (p.turn < 360))
    for later in range(1, len(FOREST)):
        mine = found[FOREST[later].name]
        for earlier in range(later):
            other = found[FOREST[earlier].name]
            i, _ = _pairs(np.column_stack([mine.x, mine.y]), np.column_stack([other.x, other.y]), FOREST[later].keep_away)  # fmt: skip
            assert len(i) == 0


def test_seeds_and_rounds():
    a, b = World(seed=1).tile(0, 0, 100, 100), World(seed=1).tile(0, 0, 100, 100)
    assert all(np.array_equal(a[k].x, b[k].x) for k in a)
    assert not np.array_equal(World(seed=2).tile(0, 0, 100, 100)["pine"].x, a["pine"].x)
    flat = (Species("tree", radius=3.0),)
    counts = [
        len(World(seed=1, species=flat, rounds=r).tile(0, 0, 120, 120)["tree"].x)
        for r in range(1, 6)
    ]
    assert counts == sorted(counts) and counts[0] < counts[-1]


def test_terrain():
    terrain = Terrain(seed=3)
    x, y = np.random.default_rng(0).uniform(-5000, 5000, (2, 20_000))
    z = terrain.height(x, y)
    assert 0 <= z.min() and z.max() <= terrain.relief
    assert np.allclose(terrain.height(x[:5], y[:5]), [terrain.height(a, b) for a, b in zip(x[:5], y[:5])])  # fmt: skip
    assert np.all(terrain.slope(x, y) < 90)


def test_rounds_to_the_end_are_one_by_one():
    """Run to the end, the rounds give what taking places one by one from the highest number down gives."""
    rng = np.random.default_rng(3)
    points = rng.uniform(0, 60, (3000, 2))
    numbers = rng.integers(0, 2**63, 3000).astype(np.uint64)
    won = _thin(points, numbers, 3.0, 500)
    i, j = _pairs(points, points, 3.0)
    taken, greedy = np.zeros(3000, dtype=bool), np.zeros(3000, dtype=bool)
    for k in np.argsort(numbers)[::-1]:
        if not taken[k]:
            greedy[k] = True
            taken[j[i == k]] = True
    assert np.array_equal(won, greedy)


def test_pairs_against_all_pairs():
    rng = np.random.default_rng(1)
    a, b = rng.uniform(-20, 20, (300, 2)), rng.uniform(-20, 20, (200, 2))
    i, j = _pairs(a, b, 2.5)
    found = sorted(zip(i.tolist(), j.tolist()))
    expected = [(p, q) for p in range(300) for q in range(200) if math.dist(a[p], b[q]) < 2.5]
    assert found == expected


def test_bridson_and_evenness():
    points = bridson(100, 100, 3.0, seed=1)
    i, j = _pairs(points, points, 3.0)
    assert np.all(i == j) and len(points) > 0.6 * 100 * 100 / 9
    rng = np.random.default_rng(2)
    assert evenness(rng.uniform(0, 200, (20_000, 2)), (0, 0, 200, 200), 5) == pytest.approx(
        1, abs=0.03
    )
    hexagonal = np.array(
        [(x + (y % 2) / 2, y * math.sqrt(3) / 2) for x in range(60) for y in range(70)]
    )
    assert evenness(hexagonal, (0, 0, 60, 70 * math.sqrt(3) / 2), 3) == pytest.approx(
        2.149, abs=0.01
    )
