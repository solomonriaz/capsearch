"""Checks the search against plain counting, and each part of the proof against brute force or a known count."""

import itertools
from math import comb, prod

import numpy as np
import pytest

from capsearch import Prover, Space, is_cap, search
from capsearch.__main__ import main
from capsearch.prove import SIZES, Geometry, moments, needed, splits
from capsearch.search import Puzzle, mirroring, orbits


def affine_maps(n):
    """How many affine maps of the space there are."""
    return 3**n * prod(3**n - 3**i for i in range(n))


def has_line(points, n):
    rows = np.array(list(points))[:, None] // 3 ** np.arange(n) % 3
    return any(((a + b + c) % 3 == 0).all() for a, b, c in itertools.combinations(rows, 3))


@pytest.fixture(scope="module")
def prover():
    return Prover()


def test_the_third_point_completes_the_line():
    space = Space(3)
    for a, b in itertools.product(range(27), repeat=2):
        c = space.third(a, b)
        assert ((space.digits[a] + space.digits[b] + space.digits[c]) % 3 == 0).all()
        assert (c == a) == (a == b)


def test_a_map_is_applied_to_the_digits():
    space, rng = Space(4), np.random.default_rng(1)
    matrix, shift = rng.integers(0, 3, (4, 4)), rng.integers(0, 3, 4)
    image = space.move(matrix, shift)
    for p in range(81):
        assert (space.digits[image[p]] == (matrix @ space.digits[p] + shift) % 3).all()


def test_is_cap_against_all_triples():
    rng = np.random.default_rng(2)
    seen = set()
    for _ in range(300):
        points = rng.choice(27, rng.integers(3, 9), replace=False)
        seen.add(is_cap(points, 3))
        assert is_cap(points, 3) == (not has_line(points, 3))
    assert seen == {True, False}
    assert not is_cap([1, 1], 2)
    assert not is_cap([9], 2)


@pytest.mark.parametrize("n", [1, 5, 8, 9])
def test_mirrorings_change_signs_and_order(n):
    rng = np.random.default_rng(3)
    for _ in range(20):
        matrix = mirroring(n, rng)
        assert ((matrix > 0).sum(0) == 1).all() and ((matrix > 0).sum(1) == 1).all()
        power, order = matrix, 1
        while (power != np.eye(n)).any():
            power, order = power @ matrix % 3, order + 1
        assert order in (1, 2, 4, 8, 16)


def test_orbits_against_plain_walking():
    space, rng = Space(4), np.random.default_rng(4)
    for _ in range(20):
        moves = [space.move(mirroring(4, rng)) for _ in range(2)]
        orbit, first = orbits(moves, 81)
        for p in range(81):
            walk, new = {p}, [p]
            while new:
                new = [int(q) for q in {m[x] for m in moves for x in new} - walk]
                walk.update(new)
            assert walk == set(np.flatnonzero(orbit == orbit[p]).tolist())
        assert len(first) == orbit.max() + 1 and (orbit[first] == np.arange(len(first))).all()


def test_the_blocked_orbits_are_counted_right():
    space, rng = Space(4), np.random.default_rng(5)
    for _ in range(15):
        puzzle = Puzzle(space, *orbits([space.move(mirroring(4, rng))], 81))
        puzzle.empty()
        for _ in range(30):
            puzzle.switch(int(rng.integers(puzzle.count)))
        inside = puzzle.taken[puzzle.orbit]
        assert puzzle.total == inside.sum()
        for i in np.flatnonzero(puzzle.alone & ~puzzle.taken):
            whole = inside | (puzzle.orbit == i)
            p = puzzle.points[i][0]
            assert puzzle.blocks[i] == whole[space.third(p, np.flatnonzero(inside))].sum()


@pytest.mark.parametrize(("n", "size"), [(3, 9), (4, 20), (5, 45), (6, 112), (7, 236), (8, 512)])
def test_search_finds_the_best_known_size(n, size):
    found = search(n, seconds=100, seed=1, target=size)
    assert len(found["points"]) == size
    assert is_cap(found["points"], n)
    for matrix in found["maps"]:
        assert set(Space(n).move(matrix)[found["points"]]) == set(found["points"])


@pytest.mark.parametrize(("n", "t"), [(4, 17), (4, 18), (4, 21), (5, 44), (5, 46), (6, 113), (7, 289)])
def test_the_three_numbers_prove_the_split(n, t):
    most = SIZES[n - 1]
    cuts, (u, v, w) = needed(n, t, most)
    every = {tuple(sorted(c, reverse=True)) for c in itertools.product(range(most + 1), repeat=3) if sum(c) == t}
    assert set(splits(t, most)) == every
    for cut in every - set(cuts):
        pairs, triples = moments(cut)
        assert u + v * pairs + w * triples <= 0
    directions = (3**n - 1) // 2
    assert u * directions + v * comb(t, 2) * (directions // 3) + w * comb(t, 3) * (directions // 9) > 0


@pytest.mark.parametrize("n", [3, 4, 5])
def test_the_sums_over_all_directions(n):
    space = Geometry(n)
    points = search(n, seconds=20, target=SIZES[n])["points"][3:]
    sums = np.array([moments(cut.tolist()) for cut in space.layers[:, :, points].sum(2)]).sum(0)
    directions = (3**n - 1) // 2
    assert len(space.layers) == directions
    assert tuple(sums) == (comb(len(points), 2) * (directions // 3), comb(len(points), 3) * (directions // 9))


def test_all_sets_inside_a_part():
    space, rng = Geometry(3), np.random.default_rng(6)
    for size in (2, 3, 4):
        allowed = rng.choice(27, 14, replace=False).tolist()
        plain = {c for c in itertools.combinations(sorted(allowed), size) if not has_line(c, 3) or size < 3}
        assert set(space.inside(sum(1 << p for p in allowed), size)) == plain


@pytest.mark.parametrize("t", [5, 6, 7, 8, 9])
def test_the_kinds_in_three_dimensions_make_up_all_sets(prover, t):
    space = prover.space(3)
    kinds = prover.caps(3, t)
    total = sum(affine_maps(3) // sum(1 for _ in space.maps(cap, cap)) for cap in kinds)
    assert total == sum(1 for _ in space.inside(space.full, t))


def test_maps_are_affine_and_complete():
    space = Geometry(2)
    square = (0, 1, 3, 4)
    found = {tuple(m.tolist()) for m in space.maps(square, square)}
    every = set()
    for numbers in itertools.product(range(3), repeat=6):
        image = space.space.move(np.array(numbers[:4]).reshape(2, 2), np.array(numbers[4:]))
        if len(set(image.tolist())) == 9 and {int(image[p]) for p in square} == set(square):
            every.add(tuple(image.tolist()))
    assert found == every and len(found) == 8


def test_stacking_layers_agrees_with_trying_all_sets(prover):
    stacked = Prover(brute=2)
    assert len(stacked.caps(3, 9)) == len(prover.caps(3, 9)) == 1
    assert stacked.caps(3, 10) == prover.caps(3, 10) == []
    assert next(prover.space(3).maps(stacked.caps(3, 9)[0], prover.caps(3, 9)[0]), None) is not None


def test_the_number_of_twenties(prover):
    (cap,) = prover.caps(4, 20)
    symmetries = sum(1 for _ in prover.space(4).maps(cap, cap))
    assert symmetries == 2880
    assert affine_maps(4) // symmetries == 682_344  # the known number of cap sets with 20 points


@pytest.mark.parametrize("t", [17, 18, 19])
def test_lists_of_neighbouring_sizes_fit_together(prover, t):
    """Counts the pairs of a set with t points inside one with t + 1 points from both sides."""
    space = prover.space(4)

    def count(cap):
        return affine_maps(4) // sum(1 for _ in space.maps(cap, cap))

    def free(cap):
        blocked = {space.third[p][q] for p in cap for q in cap}
        return space.size - len(blocked)

    smaller = sum(count(cap) * free(cap) for cap in prover.caps(4, t))
    assert smaller == sum(count(cap) * (t + 1) for cap in prover.caps(4, t + 1))


@pytest.mark.parametrize(("n", "t", "kinds"), [(4, 17, 143), (4, 18, 20), (4, 19, 1)])
def test_random_sets_are_on_the_list(prover, n, t, kinds):
    space, rng = prover.space(n), np.random.default_rng(7)
    listed = prover.caps(n, t)
    assert len(listed) == kinds
    hit = set()
    for _ in range(60):
        puzzle = Puzzle(space.space, np.arange(space.size), np.arange(space.size))
        cap = puzzle.solve(rng, rounds=60)
        if len(cap) >= t:
            cap = tuple(rng.choice(cap, t, replace=False).tolist())
            hit.update(i for i, kind in enumerate(listed) if next(space.maps(kind, cap), None) is not None)
            assert hit
    assert len(hit) >= min(kinds, 10)


def test_five_dimensions():
    log = []
    assert Prover(log.append).most(5) == 45
    assert log[-1] == "5 dimensions, 46 points: no kinds"


def test_the_last_step_to_six_dimensions(prover):
    """45 + 45 points leave no room for 23, and with room for 22 the known set with 112 points comes out."""
    space = prover.space(5)
    cap = tuple(search(5, seconds=60, target=45)["points"].tolist())
    turns = space.turns(cap)
    assert len(turns) == 720
    assert space.pairs(cap, turns, cap, 23)[0] == []
    ((points, free),) = space.pairs(cap, turns, cap, 22)[0]
    (rest,) = space.inside(free, 22)
    whole = (*cap, *(p + 243 for p in points), *(p + 486 for p in rest))
    assert len(whole) == 112 and is_cap(whole, 6)


def test_a_wrong_claim_is_noticed(monkeypatch):
    monkeypatch.setattr("capsearch.prove.SIZES", (1, 2, 4, 8, 20))
    with pytest.raises(AssertionError, match="9 points in 3 dimensions"):
        Prover().most(3)


def test_command_line(capsys, tmp_path):
    main(["find", "5", "--target", "45", "--save", str(tmp_path / "set.txt")])
    assert "45 points" in capsys.readouterr().out
    points = [int(line[::-1], 3) for line in (tmp_path / "set.txt").read_text().split()]
    assert len(points) == 45 and is_cap(points, 5)
    main(["prove", "4"])
    assert capsys.readouterr().out.endswith("The largest cap set in 4 dimensions has 20 points.\n")
