# capsearch

[![tests](https://github.com/solomonriaz/capsearch/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/capsearch/actions/workflows/tests.yml)

How many points can a set have if no three of them are on a line? In the card game SET the question is how many cards can lie on the table without a SET. Such sets are called cap sets, and the answer is known only for up to six dimensions. This program finds a set with 512 points in eight dimensions in about half a second. That is the largest size that anybody knows of. And it proves that 112 points are the most in six dimensions, in about two minutes on a laptop.

![512 points in eight dimensions as a pattern of 81 by 81 cells, and the sizes of the sets found with more or less symmetry](caps.svg)

```python
from capsearch import Prover, is_cap, search

found = search(8, seconds=60, target=512)
points = found["points"]
print(len(points), "points in 8 dimensions, no three on a line:", is_cap(points, 8))
print("symmetry left", found["orbits"], "pieces to choose from")
print()
print(Prover(log=print).most(4), "points are the most in 4 dimensions")
```

```
512 points in 8 dimensions, no three on a line: True
symmetry left 83 pieces to choose from

3 dimensions, 10 points: all sets tried
3 dimensions, 10 points: no kinds
4 dimensions, 21 points: the layers in some direction are [(9, 9, 3)], because of (-1722, 39, -7)
3 dimensions, 9 points: all sets tried
3 dimensions, 9 points: 1 kind
  9 + 9 + 3: 91 steps, 0 pairs leave room, 0 sets
4 dimensions, 21 points: no kinds
20 points are the most in 4 dimensions
```

`capsearch find 8` and `capsearch prove 6` do the same on the command line.

## Inspired by Google DeepMind

[FunSearch](https://deepmind.google/discover/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/) found the first set with 512 points in 2023. A language model wrote programs that build sets, and the best programs were improved further ([Romera-Paredes and others](https://doi.org/10.1038/s41586-023-06924-6)). The authors could read in the winning program that its set is highly symmetric. I took that as a hint. How far does a simple search get if it only looks for symmetric sets? There is no language model here, and this is no contest with FunSearch: I knew from the start that 512 is possible and that symmetry helps. This is an independent project. It is not affiliated with Google DeepMind.

## How it works

Each point has n coordinates that are 0, 1 or 2. Three points are on a line if they add up to 0, 0, ... 0, where 3 counts as 0.

**Finding.** The program draws one to three random maps that change the signs and the order of the coordinates. A set that these maps leave as it is consists of whole orbits, so all points that the maps take to each other go in together or stay out together. In eight dimensions that turns 6,561 points into about 50 to 100 pieces. With so few, a simple method is enough: add pieces at random until nothing fits, take up to three out, fill up again, and do that 150 times. Then the next maps are drawn.

**Proving.** To show that 113 points are impossible in six dimensions:

1. Cut the space into three parallel layers. There are 364 directions to do so. Each layer is a space with five dimensions, so it holds at most 45 of the points.
2. Count the pairs and the triples of points that share a layer, in all directions together. The totals are the same for every cap set with 113 points. They would be impossible to reach unless some direction has layers with 45, 45 and 23 points or with 45, 44 and 24. The program finds three whole numbers that prove this.
3. So all cap sets with 44 and 45 points in five dimensions are needed. They are found in the same way from the ones in four dimensions, and those from three dimensions, where the program tries all sets.
4. Put the first layer down. Turn the second one in every possible way, and look which points of the third layer are on no line with the two. There are never 23 of them. That takes 4 million steps, because ways that are the same by symmetry are tried once.

As a check I ran step 4 with 22 instead of 23. Exactly one way is left then, and it gives the known set with 112 points.

## Results

From `results.json`, written by `python benchmark.py`. The times are the middle and the slowest of 20 runs.

| Dimensions | Points in the space | Found | Time | Slowest | Status |
| --- | --- | --- | --- | --- | --- |
| 3 | 27 | 9 | 0.01 s | 0.01 s | proved here |
| 4 | 81 | 20 | 0.01 s | 0.01 s | proved here |
| 5 | 243 | 45 | 0.06 s | 0.22 s | proved here |
| 6 | 729 | 112 | 0.19 s | 1.14 s | proved here |
| 7 | 2,187 | 236 | 1.22 s | 7.08 s | largest known |
| 8 | 6,561 | 512 | 0.46 s | 2.08 s | largest known |
| 9 | 19,683 | 1,040 | 45 s given |  | 1,104 is known |

**Symmetry does the work.** The same search with single points finds 82 points in six dimensions and 158 in seven, in 12 seconds each. But there can also be too much of it. I tried 1,009 random symmetries in eight dimensions. All 19 sets with 512 points came from symmetries that left between 48 and 83 pieces. With fewer pieces the best had 400 points, with more 496.

**The proof** took 118 seconds with another process next to it, 83 seconds alone, and [proof.txt](proof.txt) has all steps. These are the lists it makes on the way, where sets that an affine map takes to each other count as one kind:

| Dimensions | Points | Kinds |
| --- | --- | --- |
| 3 | 9, 8, 7, 6 | 1, 3, 2, 3 |
| 4 | 20, 19, 18, 17 | 1, 1, 20, 143 |
| 5 | 45, 44 | 1, 1 |
| 6 | 113 | none |

None of these maxima is new. Pellegrino proved 20 in 1970, that there is only one kind with 45 is from [Edel, Ferret, Landjev and Storme](https://doi.org/10.1006/jcta.2002.3261) (2002), and 112 was settled by [Potechin](https://doi.org/10.1007/s10623-007-9132-z) (2008). The tests look for gaps in the lists. In three dimensions they are compared with all sets, one by one. In four dimensions random sets must be on the list, and the lists for t and t + 1 points must agree on how many sets of one kind are inside sets of the other. The symmetries of the set with 20 points give 682,344 such sets, the number that Donald Knuth counted in 2001 ([Wikipedia](https://en.wikipedia.org/wiki/Set_%28card_game%29)).

## Where it fails

- **Nine dimensions.** The search stops at 1,040 points. A set with 1,104 was built this year by [Holden](https://arxiv.org/abs/2611.19543), by a construction and not by a search.
- **Seven dimensions cannot be proved this way.** The largest known set has 236 points, and nobody knows whether there is a larger one. More than 288 are impossible ([Thackeray](https://arxiv.org/abs/2206.09804), 2022). My equations alone would allow 292.
- **Other symmetries.** The search only knows maps that change signs and swap halves, quarters and so on of the coordinates. A large set that is symmetric in another way is not found.

## Run it

```
git clone https://github.com/solomonriaz/capsearch
cd capsearch
pip install -e ".[dev]"
pytest
python benchmark.py
```

The benchmark takes about two and a half minutes with two processes.

## Limitations

The proof is a calculation by a program that nobody else has checked. It is about 300 lines long, so that can be done. For the sizes from seven dimensions on, "largest known" is what I found in the papers above and in the table of [X-evolve](https://arxiv.org/abs/2508.07932).

## License

MIT, for the code in this repository.

## License

MIT, for the code in this repository.
