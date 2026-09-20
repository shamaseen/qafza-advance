# USAGE
# python3 solutions/task4_word2vec_numpy.py
#
# NLP chapter 3, task 4 - the worked answer.

import math
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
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
pairs = []
for pos, centre in enumerate(stream):
    for off in range(1, WIN + 1):
        for other in (pos - off, pos + off):
            if 0 <= other < len(stream):
                pairs.append((centre, stream[other]))
pairs = np.array(pairs, np.int32)
rng.shuffle(pairs)
print("corpus %s: %s tokens, %s pairs" % (tier, "{:,}".format(len(tokens)), "{:,}".format(len(pairs))))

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


start_loss = loss_now()

# ------------------- 3. The loop -------------------
t0 = time.perf_counter()
for epoch in range(3):
    for s0 in range(0, len(pairs), 2048):
        batch = pairs[s0:s0 + 2048]
        c, t = batch[:, 0], batch[:, 1]
        negs = rng.choice(V, size=(len(batch), NEG), p=noise)
        # copies first: every gradient below is computed from the weights as they were
        # at the start of this step
        vc, ut, un = Win[c].copy(), Wout[t].copy(), Wout[negs].copy()
        gpos = (sigmoid(np.einsum("ij,ij->i", vc, ut)) - 1)[:, None]
        gneg = sigmoid(np.einsum("ijk,ik->ij", un, vc))[:, :, None]
        grad_c = gpos * ut + (gneg * un).sum(1)
        np.add.at(Wout, t, -LR * gpos * vc)
        np.add.at(Wout, negs.ravel(), -LR * (gneg * vc[:, None, :]).reshape(-1, DIM))
        np.add.at(Win, c, -LR * grad_c)
    print("  epoch %d  loss %.3f  %.0f s" % (epoch + 1, loss_now(), time.perf_counter() - t0))

# ------------------- 4. The checks -------------------
end_loss = loss_now()
print("\nloss %.3f -> %.3f" % (start_loss, end_loss))
assert np.isfinite(Win).all() and np.abs(Win).max() < 50, "the training diverged"
if tier.startswith("TINY"):
    # %s pairs is not a corpus: the loss has nothing to learn from, and a check on it
    # would be measuring the fallback rather than your gradient
    print("%s, %s pairs - too little text for the loss to move. Fetch the real corpus"
          % (tier, "{:,}".format(len(pairs))))
    print("(python3 -m nltk.downloader movie_reviews) and the check below will run.")
else:
    assert end_loss < start_loss * 0.9, "the loss should fall by at least 10%"
    print("training worked")


# ------------------- 5. What it learned -------------------
def near(word, n=6):
    if word not in index:
        return ["(not in the vocabulary)"]
    v = Win[index[word]]
    sims = Win @ v / (np.linalg.norm(Win, axis=1) * np.linalg.norm(v) + 1e-9)
    return [keep[j] for j in np.argsort(-sims) if keep[j] != word][:n]


for probe in ("funny", "war", "murder"):
    print("%-8s %s" % (probe, ", ".join(near(probe))))
# On 400 reviews these are rough - some neighbours are topical, some are noise. The
# chapter's own figure trains on all 2,000 and the difference is obvious, which is the
# lesson: this algorithm is not clever, it is hungry. Give it a hundred times the text
# and it gives you the vectors people quote.
