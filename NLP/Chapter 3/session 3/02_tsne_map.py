# USAGE
# python3 02_tsne_map.py
# python3 02_tsne_map.py --words 150
#
# Draw the word space on a plane, and measure how much of it survived the projection.

import argparse
import os
import sys

import numpy as np
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

ap = argparse.ArgumentParser()
ap.add_argument("-n", "--words", type=int, default=200, help="how many words to project")
args = vars(ap.parse_args())

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "session 2", "vectors.npz")
if not os.path.exists(path):
    raise SystemExit("run ../session 2/03_word2vec_numpy.py first to make vectors.npz")

data = np.load(path, allow_pickle=True)
W, words = data["W"], list(data["words"])
sub = W[:args["words"]]
names = words[:args["words"]]
print("projecting %d vectors of %d dimensions down to 2" % (len(sub), W.shape[1]))

two_d = TSNE(n_components=2, random_state=0, perplexity=20, init="pca").fit_transform(sub)

# ------------------- What survived -------------------
unit = sub / (np.linalg.norm(sub, axis=1, keepdims=True) + 1e-9)
kept = []
for i in range(len(sub)):
    hi = set(np.argsort(-(unit @ unit[i]))[1:6])
    lo = set(np.argsort(((two_d - two_d[i]) ** 2).sum(1))[1:11])
    kept.append(len(hi & lo) / 5)
print("of each word's 5 nearest neighbours in %d dimensions, %.0f%% are still among its"
      % (W.shape[1], 100 * np.mean(kept)))
print("10 nearest on the plane")

# ------------------- A text map, so this runs without matplotlib -------------------
print("\na rough map (each cell shows one word that landed there):")
rows, cols = 22, 78
grid = [[" "] * cols for _ in range(rows)]
xs, ys = two_d[:, 0], two_d[:, 1]
for (x, y), name in zip(two_d, names):
    c = int((x - xs.min()) / (xs.max() - xs.min() + 1e-9) * (cols - 9))
    r = int((y - ys.min()) / (ys.max() - ys.min() + 1e-9) * (rows - 1))
    if all(ch == " " for ch in grid[r][c:c + len(name) + 1]):
        for k, ch in enumerate(name[:8]):
            if c + k < cols:
                grid[r][c + k] = ch
print("\n".join("".join(row).rstrip() for row in grid))

print("\nThe clusters are real. The distances between them are not, the axes mean nothing,")
print("and the whole picture changes with the random seed. Use it to look, never to conclude.")
