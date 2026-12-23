"""Measures the search and runs the whole proof. Writes results.json, proof.txt and caps.svg.

Takes about two minutes with two processes. `python benchmark.py --draw` only draws the picture again.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np

from capsearch import Prover, Space, is_cap, search
from capsearch.search import Puzzle, mirroring, orbits

KNOWN = {3: 9, 4: 20, 5: 45, 6: 112, 7: 236, 8: 512, 9: 1104}  # exact up to 6, the best that is known from 7 on
SEEDS = 20
BLUE, RED, INK, SOFT = "#2563eb", "#c2410c", "#1f2937", "#64748b"


def finding():
    """How long it takes to find a set of the best known size, with 20 different seeds."""
    out = {}
    for n in range(3, 9):
        runs = [search(n, seconds=120, seed=seed, target=KNOWN[n]) for seed in range(SEEDS)]
        assert all(is_cap(run["points"], n) and len(run["points"]) == KNOWN[n] for run in runs)
        times, tries = sorted(run["seconds"] for run in runs), sorted(run["tries"] for run in runs)
        out[n] = {
            "size": KNOWN[n],
            "seconds": [round(times[SEEDS // 2], 2), round(times[-1], 2)],
            "tries": [tries[SEEDS // 2], tries[-1]],
        }
        print(n, out[n], flush=True)
    run = search(9, seconds=45, seed=0, pieces=(40, 500))
    out[9] = {"size": len(run["points"]), "seconds": [round(run["seconds"], 1)] * 2, "tries": [run["tries"]] * 2}
    print(9, out[9], flush=True)
    return out


def without_symmetry(seconds=12):
    """The same search with single points in place of orbits."""
    out = {}
    for n in (4, 5, 6, 7):
        space, rng, best, began = Space(n), np.random.default_rng(0), 0, time.perf_counter()
        puzzle = Puzzle(space, np.arange(space.size), np.arange(space.size))
        while time.perf_counter() - began < seconds and best < KNOWN[n]:
            best = max(best, len(puzzle.solve(rng)))
        out[n] = best
    print("without symmetry", out, flush=True)
    return out


def cloud(seconds=30):
    """Many tries in eight dimensions: the number of orbits and the size of the set."""
    space, rng, out, began = Space(8), np.random.default_rng(1), [], time.perf_counter()
    while time.perf_counter() - began < seconds:
        orbit, first = orbits([space.move(mirroring(8, rng)) for _ in range(rng.integers(1, 5))], space.size)
        if 20 <= len(first) <= 900:
            out.append((len(first), len(Puzzle(space, orbit, first).solve(rng))))
    print("tries in eight dimensions", len(out), "with 512 points", sum(s == 512 for _, s in out), flush=True)
    return out


def proof():
    lines, began = [], time.perf_counter()
    size = Prover(lines.append).most(6)
    print("proof:", size, "points", round(time.perf_counter() - began), "s", flush=True)
    return {"size": size, "seconds": round(time.perf_counter() - began), "log": lines}


def picture_set():
    """A set with 512 points as 81 x 81 cells, and the order of the coordinates for which it looks most regular."""
    points = search(8, seconds=60, seed=0, target=512)["points"]
    place = (points[:, None] // 3 ** np.arange(8) + 1) % 3
    best = (-1, None)
    for swap in ([4, 5, 6, 7], [5, 4, 6, 7]):
        cells = np.zeros((81, 81), bool)
        cells[place[:, swap] @ (27, 9, 3, 1), place[:, :4] @ (27, 9, 3, 1)] = True
        same = [(cells == other).all() for other in (cells[::-1], cells[:, ::-1], cells.T, cells[::-1, ::-1].T)]
        best = max(best, (int(sum(same)), np.argwhere(cells).tolist()))
    return {"mirrors": best[0], "cells": best[1]}


def draw(results):
    cell, left, top = 5.2, 20, 52
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 540" font-family="Inter, system-ui, sans-serif">',
        '<rect width="900" height="540" fill="#ffffff"/>',
    ]
    title = "512 points in eight dimensions, no three on a line"
    out.append(f'<text x="{left}" y="28" font-size="15" font-weight="600" fill="{INK}">{title}</text>')
    for i in range(10):  # the grid of 27 x 27 and 9 x 9 cells
        at, shade = i * 9 * cell, "#94a3b8" if i % 3 == 0 else "#e2e8f0"
        end = 81 * cell
        out.append(f'<path d="M{left + at:.1f} {top}v{end:.1f}M{left} {top + at:.1f}h{end:.1f}" stroke="{shade}"/>')
    for y, x in results["picture"]["cells"]:
        out.append(
            f'<rect x="{left + x * cell:.1f}" y="{top + y * cell:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
            f'rx="1.2" fill="{BLUE}"/>'
        )
    out.append(
        f'<text x="{left}" y="{top + 81 * cell + 24:.0f}" font-size="12" fill="{SOFT}">'
        "Each of the 6,561 cells is one point of the space.</text>"
    )
    # sizes against the number of orbits
    x0, y0, width, height = 520, 473, 350, 421
    low, high = np.log10(20), np.log10(900)
    across = lambda count: x0 + (np.log10(count) - low) / (high - low) * width
    up = lambda size: y0 - (size - 200) / 350 * height
    out.append(
        f'<text x="{x0 - 30}" y="28" font-size="15" font-weight="600" fill="{INK}">'
        "Size of the set, by how much symmetry it has</text>"
    )
    for size in (200, 300, 400, 500):
        out.append(f'<path d="M{x0} {up(size):.1f}h{width}" stroke="#e2e8f0"/>')
        out.append(
            f'<text x="{x0 - 8}" y="{up(size) + 4:.1f}" font-size="12" fill="{SOFT}" text-anchor="end">{size}</text>'
        )
    for count in (20, 50, 100, 200, 500):
        out.append(
            f'<text x="{across(count):.1f}" y="{y0 + 18}" font-size="12" fill="{SOFT}" text-anchor="middle">{count}</text>'
        )
    out.append(
        f'<text x="{x0 + width / 2}" y="{y0 + 38}" font-size="12" fill="{SOFT}" text-anchor="middle">'
        "pieces that the symmetry leaves to choose from</text>"
    )
    for count, size in results["cloud"]:
        colour, opacity = (RED, 0.75) if size == 512 else (BLUE, 0.3)
        out.append(
            f'<circle cx="{across(count):.1f}" cy="{up(max(size, 200)):.1f}" r="3" fill="{colour}" '
            f'fill-opacity="{opacity}"/>'
        )
    out.append(
        f'<text x="{x0 + width}" y="{up(512) - 10:.1f}" font-size="12" fill="{RED}" text-anchor="end">'
        "512, the largest that is known</text>"
    )
    out.append("</svg>")
    Path("caps.svg").write_text("\n".join(out) + "\n")


def main():
    if "--draw" in sys.argv:
        draw(json.loads(Path("results.json").read_text()))
        return
    with ProcessPoolExecutor(2) as pool:
        proving = pool.submit(proof)
        jobs = {f.__name__: pool.submit(f) for f in (finding, without_symmetry, cloud, picture_set)}
        results = {"proof": proving.result()} | {name: job.result() for name, job in jobs.items()}
    results["picture"] = results.pop("picture_set")
    results["finding"] = {str(n): row for n, row in results["finding"].items()}
    Path("proof.txt").write_text("\n".join(results["proof"].pop("log")) + "\n")
    Path("results.json").write_text(json.dumps(results, separators=(",", ":")) + "\n")
    draw(results)


if __name__ == "__main__":
    main()
