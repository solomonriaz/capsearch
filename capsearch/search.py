"""Looks for large cap sets that look the same after certain mirrorings.

First a small random group of symmetries is drawn. It cuts the space into orbits, and an orbit is taken as a whole or not
at all. That leaves a few hundred pieces instead of thousands of points, and among them a simple search goes a long way.
"""

import time

import numpy as np

from .space import Space, is_cap


def mirroring(n, rng):
    """A random map that changes signs and swaps halves, quarters and so on of the coordinates.

    Such maps form a group whose order is a power of two.
    """

    def block(size):
        if size == 1:
            return rng.choice([1, 2], (1, 1))
        half = size // 2
        out = np.zeros((size, size), int)
        swap = half * int(rng.random() < 0.5)
        out[:half, swap : swap + half] = block(half)
        out[half:, half - swap : size - swap] = block(half)
        return out

    matrix, at = np.zeros((n, n), int), 0
    for size in (2**k for k in reversed(range(n.bit_length())) if n >> k & 1):
        matrix[at : at + size, at : at + size] = block(size)
        at += size
    return matrix


def orbits(moves, size):
    """For each point the number of its orbit, and for each orbit one point."""
    label = np.arange(size)
    while True:
        new = label
        for move in moves:
            new = np.minimum(new, new[move])
            back = new.copy()
            back[move] = np.minimum(new, new[move])
            new = back
        if (new == label).all():
            first, orbit = np.unique(label, return_inverse=True)
            return orbit, first
        label = new


class Puzzle:
    """Which orbits can be together? Orbit i can be added as long as `blocks[i]` is 0.

    It counts the taken points whose line through a point of orbit i ends in a taken orbit or in orbit i.
    """

    def __init__(self, space, orbit, first):
        self.orbit, self.count = orbit, len(first)
        self.sizes = np.bincount(self.orbit)
        self.points = np.split(np.argsort(self.orbit, kind="stable"), np.cumsum(self.sizes)[:-1])
        third = self.orbit.astype(np.int16)[space.third(first[:, None], np.arange(space.size))]
        self.third = [third[:, p] for p in self.points]  # the orbit of the third point, for a point of each orbit
        every = np.arange(self.count)
        self.pairs = np.stack([(self.third[i][i][:, None] == every).sum(0) for i in every])
        self.pairs[every, every] -= 1
        self.alone = np.diag(self.pairs) == 0  # orbits without a line of their own

    def empty(self):
        self.taken = np.zeros(self.count, bool)
        self.blocks = np.where(self.alone, 0, 10**9)
        self.total = 0

    def switch(self, i):
        """Takes orbit i or puts it back."""
        sign = -1 if self.taken[i] else 1
        self.taken[i] = False
        other = self.third[i]
        self.blocks += sign * (2 * self.taken[other].sum(1) + (other == i).sum(1) + self.pairs[:, i])
        self.taken[i] = sign > 0
        self.total += sign * int(self.sizes[i])

    def fill(self, rng, without=-1):
        """Takes free orbits at random, larger ones more often, until none is left."""
        while True:
            free = (self.blocks == 0) & ~self.taken
            if without >= 0:
                free[without] = False
            (free,) = np.nonzero(free)
            if not len(free):
                return
            self.switch(free[np.argmax(self.sizes[free] * rng.random(len(free)))])

    def solve(self, rng, rounds=150, patience=4.0):
        """Again and again puts back up to three orbits and fills up. A loss is kept with a small chance."""
        self.empty()
        self.fill(rng)
        best, kept = self.total, self.taken.copy()
        for _ in range(rounds):
            before, was = self.total, self.taken.copy()
            (inside,) = np.nonzero(self.taken)
            out = rng.choice(inside, min(len(inside), 1 + int(rng.integers(3))), replace=False)
            for i in out:
                self.switch(i)
            self.fill(rng, out[0])
            self.fill(rng)
            if self.total > best:
                best, kept = self.total, self.taken.copy()
            if self.total < before - rng.exponential(patience):
                for i in np.flatnonzero(self.taken & ~was):
                    self.switch(i)
                for i in np.flatnonzero(was & ~self.taken):
                    self.switch(i)
        return np.flatnonzero(kept[self.orbit])


def search(n, seconds=10.0, seed=0, target=None, pieces=(20, 300)):
    """The largest cap set found in the time, as a dict with the points, the maps that keep it and the tries."""
    rng, space = np.random.default_rng(seed), Space(n)
    began, best, tries = time.perf_counter(), {"points": np.arange(0)}, 0
    while time.perf_counter() - began < seconds:
        maps = [mirroring(n, rng) for _ in range(rng.integers(1, 4))]
        orbit, first = orbits([space.move(m) for m in maps], space.size)
        if not pieces[0] <= len(first) <= pieces[1]:
            continue
        tries += 1
        puzzle = Puzzle(space, orbit, first)
        points = puzzle.solve(rng)
        if len(points) > len(best["points"]):
            best = {"points": points, "maps": maps, "orbits": puzzle.count, "seconds": time.perf_counter() - began}
            if target and len(points) >= target:
                break
    assert is_cap(best["points"], n)
    return best | {"tries": tries}
