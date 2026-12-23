"""Points, lines and maps of the space F_3^n.

A point is a whole number, and its n digits in base 3 are its coordinates. Three different points a, b, c are on a line
if a + b + c = 0 in every digit. A cap set is a set of points with no line in it.
"""

import numpy as np


class Space:
    def __init__(self, n):
        self.n, self.size = n, 3**n
        self.cut = 3 ** (n // 2)
        self.digits = np.arange(self.size)[:, None] // 3 ** np.arange(n) % 3
        self.low = self._thirds(n // 2)
        self.high = self._thirds(n - n // 2) * self.cut

    @staticmethod
    def _thirds(n):
        digits = np.arange(3**n)[:, None] // 3 ** np.arange(n) % 3
        return (-(digits[:, None] + digits[None]) % 3) @ 3 ** np.arange(n)

    def third(self, a, b):
        """The point on the line through a and b that is neither of them. If a = b it is the same point again."""
        return self.high[a // self.cut, b // self.cut] + self.low[a % self.cut, b % self.cut]

    def move(self, matrix, shift=0):
        """Where the map x -> matrix x + shift takes each point."""
        return ((self.digits @ np.asarray(matrix).T + shift) % 3) @ 3 ** np.arange(self.n)


def is_cap(points, n):
    """Checks a set in the plain way: no two points have the third one of their line in the set."""
    rows = [tuple(int(p) // 3**i % 3 for i in range(n)) for p in points]
    there = set(rows)
    if len(there) < len(rows) or any(not 0 <= p < 3**n for p in points):
        return False
    return not any(
        tuple(-(x + y) % 3 for x, y in zip(a, b, strict=True)) in there for i, a in enumerate(rows) for b in rows[:i]
    )
