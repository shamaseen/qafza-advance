# USAGE
# python3 04_nearest_neighbours.py                   (trains quickly if vectors.npz is missing)
# python3 04_nearest_neighbours.py --word funny
#
# Query the vectors you trained: nearest neighbours, and the analogy arithmetic that
# word vectors are famous for - including where it fails on a corpus this small.

import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("-w", "--word", default=None, help="a word to look up")
args = vars(ap.parse_args())

path = os.path.join(HERE, "vectors.npz")
if not os.path.exists(path):
    print("no vectors.npz yet - running 03_word2vec_numpy.py first")
    subprocess.run([sys.executable, os.path.join(HERE, "03_word2vec_numpy.py"), "--epochs", "3"], check=True)

data = np.load(path, allow_pickle=True)
W, words = data["W"], list(data["words"])
index = {w: i for i, w in enumerate(words)}
UNIT = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
print("%s vectors of %d dimensions" % ("{:,}".format(len(words)), W.shape[1]))


def near(word, n=8):
    if word not in index:
        return []
    sims = UNIT @ UNIT[index[word]]
    return [(words[j], float(sims[j])) for j in np.argsort(-sims) if words[j] != word][:n]


# ------------------- Neighbours -------------------
probes = [args["word"]] if args["word"] else ["funny", "war", "woman", "murder", "police"]
for probe in probes:
    hits = near(probe)
    print("\n%-8s %s" % (probe, ", ".join("%s %.2f" % t for t in hits) if hits else "not in the vocabulary"))

# ------------------- Analogies -------------------
def analogy(a, b, c, n=3):
    """a is to b as c is to ?"""
    if any(w not in index for w in (a, b, c)):
        return []
    v = UNIT[index[b]] - UNIT[index[a]] + UNIT[index[c]]
    v /= np.linalg.norm(v)
    sims = UNIT @ v
    return [(words[j], float(sims[j])) for j in np.argsort(-sims) if words[j] not in (a, b, c)][:n]


print("\nanalogies, a : b :: c : ?")
for a, b, c in (("man", "woman", "king"), ("good", "better", "bad"), ("actor", "actress", "he")):
    got = analogy(a, b, c)
    print("  %-6s : %-8s :: %-6s : %s" % (a, b, c, ", ".join(w for w, _ in got) if got else "a word is missing"))

print("\nThe famous king - man + woman = queen does not work here, and it is worth knowing why:")
print("these vectors come from a few hundred film reviews. Analogies need a corpus of")
print("billions of words, which is exactly why people download vectors instead of training them.")
