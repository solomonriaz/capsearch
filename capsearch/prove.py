"""Proves how large a cap set can be.

The space is cut into three parallel layers in every possible direction. In a cap set with t points the sizes of the
layers obey three equations, whatever the set looks like. They force one direction in which two layers are nearly as
large as they can be. Such layers are known from one dimension below, so all sets of that kind can be put together:
the first layer as it is, the second one turned in every way, and the third one from the points that are left over.

Sets of points are whole numbers in most places, bit p stands for point p.
"""

import itertools
from math import comb

import numpy as np

from .search import search
from .space import Space

SIZES = (1, 2, 4, 9, 20, 45, 112)  # what is to be proved for 0, 1, 2 ... dimensions


def splits(t, most):
    """All ways to put t points into three layers with at most `most` each, the easiest ones for the search first."""
    found = [(a, b, t - a - b) for a in range(most + 1) for b in range(a + 1) if 0 <= t - a - b <= b]
    return sorted(found, key=lambda s: (s[2], -s[1]))


def moments(split):
    """The pairs and the triples of points that share a layer."""
    return tuple(sum(comb(x, k) for x in split) for k in (2, 3))


def needed(n, t, most):
    """One of these splits must occur in some direction, and three whole numbers that prove it.

    Two different points are in one layer for (3**(n-1) - 1) / 2 directions, three points that are not on a line for
    (3**(n-2) - 1) / 2. So the sums of `moments` over all directions are known. With the three numbers (u, v, w), every
    split that is not in the list has u + v * pairs + w * triples <= 0, but the sum over all directions is above 0.
    """
    ways = splits(t, most)
    directions = (3**n - 1) // 2
    pairs = comb(t, 2) * ((3 ** (n - 1) - 1) // 2)
    triples = comb(t, 3) * ((3 ** (n - 2) - 1) // 2)
    for k in range(len(ways) + 1):
        rest = [moments(s) for s in ways[k:]]
        for line in lines_through(rest):
            if line[0] * directions + line[1] * pairs + line[2] * triples > 0:
                return ways[:k], line
    raise AssertionError("the equations contradict each other")


def lines_through(points):
    """Lines with all points on one side, as (u, v, w) with u + v x + w y <= 0 for each point (x, y)."""
    points = sorted(set(points))
    if not points:
        yield 1, 0, 0
        return
    low, high = points[0][0], points[-1][0]
    yield low, -1, 0
    yield -high, 1, 0
    for sign in (1, -1):  # below all of them, then above all of them
        hull = []
        for x, y in points:
            y *= sign
            while len(hull) > 1 and (hull[-1][1] - hull[-2][1]) * (x - hull[-1][0]) >= (y - hull[-1][1]) * (
                hull[-1][0] - hull[-2][0]
            ):
                hull.pop()
            hull.append((x, y))
        for (x, y), (x2, y2) in itertools.pairwise(hull):
            if x2 > x:
                yield y * (x2 - x) - x * (y2 - y), y2 - y, -sign * (x2 - x)


class Geometry:
    """One space with everything that the proof needs to know about it."""

    def __init__(self, n):
        self.n, self.size, self.space = n, 3**n, Space(n)
        every = np.arange(self.size)
        self.thirds = self.space.third(every[:, None], every)
        self.third = self.thirds.tolist()
        self.plus = self.thirds[0][self.thirds]
        self.full = (1 << self.size) - 1
        forms = [f for f in range(1, self.size) if self.space.digits[f][self.space.digits[f] > 0][0] == 1]
        values = self.space.digits[forms] @ self.space.digits.T % 3
        self.layers = values[:, None] == np.arange(3)[:, None]  # direction, layer, point

    def inside(self, allowed, size, chosen=()):
        """All cap sets of a size that contain the chosen points and otherwise only allowed ones."""
        if len(chosen) == size:
            yield chosen
            return
        while allowed and allowed.bit_count() >= size - len(chosen):
            p = (allowed & -allowed).bit_length() - 1
            allowed &= allowed - 1
            left = allowed
            for q in chosen:
                left &= ~(1 << self.third[p][q])
            yield from self.inside(left, size, (*chosen, p))

    def spanning(self, size):
        """All cap sets of a size that contain 0 and the n points next to it. Any set that spans the space can be moved
        there."""
        basis = (0, *(3**i for i in range(self.n)))
        allowed = self.full
        for p in basis:
            allowed &= ~(1 << p)
        for p, q in itertools.combinations(basis, 2):
            allowed &= ~(1 << self.third[p][q])
        return list(self.inside(allowed, size, basis))

    def frame(self, cap):
        """Orders the points of a set so that the first ones lie in small flats with many points of the set."""
        rest, order = np.isin(np.arange(self.size), cap), []
        while rest.sum() > 1:
            parts = self.layers.reshape(-1, self.size) & rest
            sizes = parts.sum(1)
            part = parts[np.where(sizes < rest.sum(), sizes, 0).argmax()]
            order = [*np.flatnonzero(rest & ~part), *order]
            rest = part
        return [int(p) for p in (*np.flatnonzero(rest), *order)]

    def span(self, cap):
        """All points of the space, in the order in which the points of a set span it."""
        span = np.array([cap[0]])
        for p in cap:
            if p not in span:
                step = self.plus[p, self.third[0][cap[0]]]
                span = np.concatenate([span, self.plus[span, step], self.plus[span, self.third[0][step]]])
        return span

    def marks(self, cap):
        """For each point of a set, the sizes of the layers around it in all directions. Affine maps do not change it."""
        among = self.layers[:, :, list(cap)]
        sizes = among.sum(2)
        cut = np.sort(sizes, 1) @ (1, 1000, 10**6)
        own = (among * sizes[:, :, None]).sum(1)
        return np.sort(own * 10**9 + cut[:, None], 0).T

    def maps(self, a, b):
        """All affine maps that take the set a to the set b, as arrays with the image of each point."""
        number = (
            np.unique(np.concatenate([self.marks(a), self.marks(b)]), axis=0, return_inverse=True)[1].reshape(-1) + 1
        )
        marks = np.zeros((2, self.size), int)
        marks[0, list(a)], marks[1, list(b)] = number[: len(a)], number[len(a) :]
        span = self.span(self.frame(a))
        pattern, marks, where = marks[0, span], marks[1], np.argsort(span)

        def grow(image):
            """`image` has the images of the first points of `span`."""
            size = len(image)
            if size == self.size:
                yield image[where]
                return
            fits = marks == marks_of_basis[size]
            fits[image] = False
            steps = self.plus[np.flatnonzero(fits), self.third[0][image[0]]][:, None]
            wider = np.concatenate([self.plus[image, steps], self.plus[image, self.thirds[0][steps]]], 1)
            for new in wider[(marks[wider] == pattern[size : 3 * size]).all(1)]:
                yield from grow(np.concatenate([image, new]))

        marks_of_basis = {3**k: pattern[3**k] for k in range(self.n)}
        for p in np.flatnonzero(marks == pattern[0]):
            yield from grow(np.array([p]))

    def turns(self, cap):
        """The maps that keep a set, seen from 0: how they turn the step from one point to another."""
        return np.unique([self.plus[m, self.third[0][m[0]]] for m in self.maps(cap, cap)], axis=0)

    def kinds(self, caps):
        """One of each kind."""
        found = {}
        for cap in dict.fromkeys(tuple(sorted(c)) for c in caps):
            alike = found.setdefault(tuple(sorted(map(tuple, self.marks(cap).tolist()))), [])
            if not any(next(self.maps(k, cap), None) is not None for k in alike):
                alike.append(cap)
        return [cap for alike in found.values() for cap in alike]

    def pairs(self, a, turns, b, room):
        """Puts affine images of b next to a, if at least `room` points of the third layer are on no line with them.

        Moving the second layer moves the third one the other way, so the first point of b can go to 0. Images that only
        differ by a map that keeps a are alike, and one of them is enough. Gives back pairs of an image and the free
        points, and how many steps were tried.
        """
        clear = [self.full & ~sum(1 << self.third[p][q] for p in a) for q in range(self.size)]
        plus, minus = self.plus.tolist(), self.third[0]
        places = np.flatnonzero(np.isin(self.span(self.frame(b)), b)).tolist()
        found, tried = {}, 0

        def grow(flat, points, free, still):
            """`flat` has the images of the first points of the span, `still` the turns that keep all of them."""
            nonlocal tried
            size = len(flat)
            if size == self.size:
                found.setdefault(self.form(points, turns), (points, free))
                return
            new = [(p % size, p >= 2 * size) for p in places if size <= p < 3 * size]
            taken = set(flat)
            lowest = still.min(0).tolist() if len(still) > 1 else range(self.size)
            for step in range(1, self.size):
                if step in taken or lowest[step] < step:
                    continue
                tried += 1
                left, more, back = free, [], minus[step]
                for place, twice in new:
                    p = plus[flat[place]][back if twice else step]
                    left &= clear[p]
                    if left.bit_count() < room:
                        break
                    more.append(p)
                else:
                    wider = flat + [plus[p][step] for p in flat] + [plus[p][back] for p in flat]
                    grow(wider, points + more, left, still[still[:, step] == step])

        grow([0], [0], clear[0], turns)
        return list(found.values()), tried

    def form(self, points, turns):
        """The same for all sets that differ by a translation and one of the turns."""
        moved = turns[:, points]
        rows = np.sort(self.plus[moved[:, None], self.thirds[0][moved][:, :, None]], 2).reshape(-1, len(points))
        for column in range(len(points)):
            rows = rows[rows[:, column] == rows[:, column].min()]
            if len(rows) == 1:
                break
        return tuple(rows[0].tolist())


class Prover:
    """Goes up from one dimension to the next. `log` gets a line for each step of the proof.

    Up to `brute` dimensions all sets are tried one by one.
    """

    def __init__(self, log=lambda line: None, brute=3):
        self.log, self.brute = log, brute
        self.spaces, self.known, self.turned = {}, {}, {}

    def space(self, n):
        if n not in self.spaces:
            self.spaces[n] = Geometry(n)
        return self.spaces[n]

    def turns(self, n, cap):
        if cap not in self.turned:
            self.turned[cap] = self.space(n).turns(cap)
        return self.turned[cap]

    def most(self, n):
        """The size of the largest cap set in n dimensions: one of that size is found, and one point more is refuted."""
        size = SIZES[n]
        if n > self.brute:
            assert len(search(n, seconds=600, target=size)["points"]) == size
        else:
            assert n == 0 or self.space(n).spanning(size)
        if n and self.caps(n, size + 1):
            raise AssertionError(f"there is a cap set with {size + 1} points in {n} dimensions")
        return size

    def caps(self, n, t):
        """All cap sets with t points in n dimensions, one of each kind. Sets that fit into n - 1 are left out."""
        if (n, t) in self.known:
            return self.known[n, t]
        if n <= self.brute:
            found = self.space(n).spanning(t)
            self.log(f"{n} dimensions, {t} points: all sets tried")
        else:
            cuts, line = needed(n, t, self.most(n - 1))
            self.log(f"{n} dimensions, {t} points: the layers in some direction are {cuts}, because of {line}")
            found = [cap for cut in cuts for cap in self.stacks(n - 1, *cut)]
        self.known[n, t] = kinds = self.space(n).kinds(found)
        self.log(f"{n} dimensions, {t} points: {len(kinds) or 'no'} {'kind' if len(kinds) == 1 else 'kinds'}")
        return kinds

    def stacks(self, n, first, middle, last):
        """All cap sets one dimension higher with these three layers."""
        assert middle > SIZES[n - 1]  # else a layer could be flat, and flat sets are not in the lists
        space, size = self.space(n), 3**n
        a, b = self.caps(n, first), self.caps(n, middle)
        couples = itertools.combinations_with_replacement(a, 2) if first == middle else itertools.product(a, b)
        found, tried, fit = [], 0, 0
        for couple in couples:
            # the layer with more symmetry stays as it is, that leaves less to try for the other one
            still, turned = sorted(couple, key=lambda cap: -len(self.turns(n, cap)))
            pairs, steps = space.pairs(still, self.turns(n, still), turned, last)
            tried, fit = tried + steps, fit + len(pairs)
            for points, free in pairs:
                for rest in space.inside(free, last):
                    found.append((*still, *(p + size for p in points), *(p + 2 * size for p in rest)))
        self.log(f"  {first} + {middle} + {last}: {tried:,} steps, {fit} pairs leave room, {len(found)} sets")
        return found
