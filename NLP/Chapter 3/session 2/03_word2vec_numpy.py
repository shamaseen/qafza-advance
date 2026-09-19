# USAGE
# python3 03_word2vec_numpy.py
# python3 03_word2vec_numpy.py --epochs 5 --dim 64
#
# Skip-gram with negative sampling, written out. Two matrices, one loop, no framework.

import argparse
import math
import os
import sys
import time
from collections import Counter

import numpy as np
from nltk.tokenize import word_tokenize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-e", "--epochs", type=int, default=3)
ap.add_argument("-d", "--dim", type=int, default=64)
ap.add_argument("-v", "--vocab", type=int, default=3000)
ap.add_argument("--docs", type=int, default=500, help="reviews per class")
args = vars(ap.parse_args())

texts, _, tier = ND.movie_reviews(args["docs"])
tokens = [w.lower() for t in texts for w in word_tokenize(t) if w.isalpha()]
freq = Counter(tokens)
V, DIM, WIN, NEG, LR = args["vocab"], args["dim"], 3, 5, 0.025
keep = [w for w, _ in freq.most_common(V)]
index = {w: i for i, w in enumerate(keep)}

# ------------------- Subsample the very frequent words -------------------
rng = np.random.default_rng(0)
kept_total = sum(freq[w] for w in keep)
drop = {w: max(0.0, 1 - math.sqrt(1e-4 / (freq[w] / kept_total))) for w in keep}
stream = [index[w] for w in tokens if w in index and rng.random() > drop[w]]
print("corpus %s: %s tokens -> %s after subsampling"
      % (tier, "{:,}".format(len(tokens)), "{:,}".format(len(stream))))

# ------------------- Every (centre, context) pair -------------------
pairs = []
for pos, centre in enumerate(stream):
    for off in range(1, WIN + 1):
        for other in (pos - off, pos + off):
            if 0 <= other < len(stream):
                pairs.append((centre, stream[other]))
pairs = np.array(pairs, np.int32)
rng.shuffle(pairs)
print("training pairs: %s" % "{:,}".format(len(pairs)))

# ------------------- Two matrices, one loop -------------------
Win = rng.normal(0, 0.1, (V, DIM))          # the vectors you keep
Wout = np.zeros((V, DIM))                   # the vectors you throw away
noise = np.array([freq[w] for w in keep], float) ** 0.75
noise /= noise.sum()


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -8, 8)))


t0 = time.perf_counter()
for epoch in range(args["epochs"]):
    for start in range(0, len(pairs), 2048):
        batch = pairs[start:start + 2048]
        c, t = batch[:, 0], batch[:, 1]
        negs = rng.choice(V, size=(len(batch), NEG), p=noise)
        # read every weight this step needs BEFORE writing any of them, or the update
        # feeds back on itself and the whole thing diverges
        vc, ut, un = Win[c].copy(), Wout[t].copy(), Wout[negs].copy()
        gpos = (sigmoid(np.einsum("ij,ij->i", vc, ut)) - 1)[:, None]
        gneg = sigmoid(np.einsum("ijk,ik->ij", un, vc))[:, :, None]
        grad_c = gpos * ut + (gneg * un).sum(1)
        np.add.at(Wout, t, -LR * gpos * vc)
        np.add.at(Wout, negs.ravel(), -LR * (gneg * vc[:, None, :]).reshape(-1, DIM))
        np.add.at(Win, c, -LR * grad_c)
    loss = float(np.mean([-math.log(sigmoid(Win[a] @ Wout[b]) + 1e-9) for a, b in pairs[:300]]))
    print("  epoch %d/%d   loss %.3f   %.0f s" % (epoch + 1, args["epochs"], loss, time.perf_counter() - t0))

assert np.isfinite(Win).all() and np.abs(Win).max() < 50, "the training diverged"


# ------------------- What it learned -------------------
def near(word, n=6):
    if word not in index:
        return []
    v = Win[index[word]]
    sims = Win @ v / (np.linalg.norm(Win, axis=1) * np.linalg.norm(v) + 1e-9)
    return [keep[j] for j in np.argsort(-sims) if keep[j] != word][:n]


for probe in ("funny", "war", "woman", "murder"):
    print("%-8s %s" % (probe, ", ".join(near(probe))))

np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors.npz"),
         W=Win, words=np.array(keep))
print("\nvectors saved to vectors.npz - the next script reads them")
