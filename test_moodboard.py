"""Checks the search logic with made-up vectors (no model needed)."""
import time

import numpy as np

from moodboard import MoodBoard

rng = np.random.default_rng(0)


def fake_text(texts):
    return rng.normal(size=(len(texts), 512))


vectors = rng.normal(size=(3000, 512))
vectors[1] = vectors[0]                      # an exact copy of photo 0
vectors[3] = vectors[2]                      # two identical photos
board = MoodBoard(vectors, fake_text)

start = time.perf_counter()
found = [i for i, _ in board.search(vectors[0], [0, 0, 0])]
assert time.perf_counter() - start < 1
assert len(found) == 12
assert 0 not in found and 1 not in found     # upload is not echoed back
found = [i for i, _ in board.search(vectors[2] + vectors[5], [0, 0, 0])]
assert not (2 in found and 3 in found)       # no twin results
assert found != [i for i, _ in board.search(vectors[2] + vectors[5], [1, 0, 0])]
print("All checks passed")
