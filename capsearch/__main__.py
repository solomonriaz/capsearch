"""capsearch find 8, or capsearch prove 6"""

import argparse
import time
from pathlib import Path

import numpy as np

from .prove import SIZES, Prover
from .search import search


def main(argv=None):
    parser = argparse.ArgumentParser(prog="capsearch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    find = commands.add_parser("find", help="look for a large cap set")
    find.add_argument("n", type=int, choices=range(3, 10), metavar="N", help="dimensions, 3 to 9")
    find.add_argument("--seconds", type=float, default=20.0)
    find.add_argument("--seed", type=int, default=0)
    find.add_argument("--target", type=int, help="stop when a set of this size is found")
    find.add_argument("--save", type=Path, help="write the points to a file, one a line")
    prove = commands.add_parser("prove", help="prove how large a cap set can be")
    prove.add_argument("n", type=int, choices=range(1, len(SIZES)), metavar="N", help="dimensions, 1 to 6")
    args = parser.parse_args(argv)
    if args.command == "find":
        found = search(args.n, args.seconds, args.seed, args.target)
        print(f"{len(found['points'])} points, found after {found['seconds']:.1f} s and {found['tries']} tries")
        if args.save:
            digits = found["points"][:, None] // 3 ** np.arange(args.n) % 3
            args.save.write_text("".join("".join(map(str, row)) + "\n" for row in digits.tolist()))
    else:
        began = time.perf_counter()
        size = Prover(lambda line: print(f"{time.perf_counter() - began:6.1f} s  {line}", flush=True)).most(args.n)
        print(f"The largest cap set in {args.n} dimensions has {size} points.")


if __name__ == "__main__":
    main()
