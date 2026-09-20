# USAGE
# python3 task4_word2vec_numpy.py
#
# NLP chapter 3, task 4 - train the vectors instead of counting them
# Fill in the TODOs. The worked answer is in solutions/task4_word2vec_numpy.py.

import math
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, _, tier = ND.movie_reviews(200)
tokens = [w.lower() for t in texts for w in ND.tokenise(t) if w.isalpha()]
freq = Counter(tokens)
V, DIM, WIN, NEG, LR = min(1500, len(freq)), 48, 2, 5, 0.025   # V cannot exceed the vocabulary
keep = [w for w, _ in freq.most_common(V)]
index = {w: i for i, w in enumerate(keep)}
rng = np.random.default_rng(0)
# subsample the very frequent words, as word2vec does: without this, 'the' is both the
# commonest context and the commonest negative sample, and the loss never settles
kept_total = sum(freq[w] for w in keep)
drop = {w: max(0.0, 1 - math.sqrt(1e-4 / (freq[w] / kept_total))) for w in keep}
stream = [index[w] for w in tokens if w in index and rng.random() > drop[w]]

# ------------------- 1. The training pairs -------------------
# TODO 1: every (centre, context) pair within WIN positions, as an int array.
pairs = np.zeros((0, 2), np.int32)
print("pairs:", "{:,}".format(len(pairs)))

# ------------------- 2. The two matrices -------------------
Win = rng.normal(0, 0.1, (V, DIM))
Wout = np.zeros((V, DIM))
noise = np.array([freq[w] for w in keep], float) ** 0.75
noise /= noise.sum()


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -8, 8)))


# a fixed evaluation set with fixed negatives, so the number means something between epochs
EVAL = pairs[:500] if len(pairs) else np.zeros((0, 2), np.int32)
EVAL_NEG = (np.random.default_rng(7).choice(V, size=(len(EVAL), NEG), p=noise)
            if len(EVAL) else np.zeros((0, NEG), np.int32))


def loss_now():
    """The real skip-gram objective: the positive pair, and the NEG negatives."""
    if not len(EVAL):
        return 0.0
    c, t = EVAL[:, 0], EVAL[:, 1]
    pos = -np.log(sigmoid(np.einsum("ij,ij->i", Win[c], Wout[t])) + 1e-9)
    neg = -np.log(1 - sigmoid(np.einsum("ijk,ik->ij", Wout[EVAL_NEG], Win[c])) + 1e-9).sum(1)
    return float((pos + neg).mean())


start_loss = loss_now() if len(pairs) else 0.0

# ------------------- 4. The checks -------------------
if not len(pairs):
    print("\nfill in the TODOs above and these checks will run")
else:
    end_loss = loss_now()
    print("loss %.3f -> %.3f" % (start_loss, end_loss))
    assert np.isfinite(Win).all() and np.abs(Win).max() < 50, "the training diverged"
    assert tier.startswith("TINY") or end_loss < start_loss * 0.9, \
        "the loss should fall by at least 10%"
    print("training worked")

# TODO 3: print the nearest neighbours of 'funny' and 'war' and see whether they mean anything.
