# USAGE
# python3 01_cooccurrence.py
# python3 01_cooccurrence.py --window 2
#
# "You shall know a word by the company it keeps." Count the company, and you already
# have a representation where similar words are close.

import argparse
import os
import sys
from collections import Counter

import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-w", "--window", type=int, default=4, help="how many words either side to count")
ap.add_argument("-v", "--vocab", type=int, default=2000, help="how many words to keep")
args = vars(ap.parse_args())

texts, _, tier = ND.movie_reviews(200)
tokens = [w.lower() for t in texts for w in word_tokenize(t) if w.isalpha()]
freq = Counter(tokens)
STOP = set(stopwords.words("english"))
keep = [w for w, _ in freq.most_common(args["vocab"] + 600) if w not in STOP][:args["vocab"]]
index = {w: i for i, w in enumerate(keep)}
print("corpus %s: %s tokens, keeping the %s commonest non-stopwords"
      % (tier, "{:,}".format(len(tokens)), "{:,}".format(len(keep))))

# ------------------- Count the neighbours -------------------
CO = np.zeros((len(keep), len(keep)), np.float32)
ids = [index.get(w, -1) for w in tokens]
for pos, wid in enumerate(ids):
    if wid < 0:
        continue
    for off in range(1, args["window"] + 1):
        for other in (pos - off, pos + off):
            if 0 <= other < len(ids) and ids[other] >= 0:
                CO[wid, ids[other]] += 1
print("matrix %s x %s, %.1f%% of it non-zero"
      % ("{:,}".format(len(keep)), "{:,}".format(len(keep)), 100 * (CO > 0).mean()))

# ------------------- What one row looks like -------------------
for probe in ("murder", "school", "alien"):
    if probe not in index:
        continue
    row = CO[index[probe]]
    top = np.argsort(-row)[:8]
    print("\nwords that appear near %r:" % probe)
    print("  " + ", ".join("%s (%d)" % (keep[j], row[j]) for j in top))

# ------------------- Similar rows mean similar words -------------------
norm = CO / (np.linalg.norm(CO, axis=1, keepdims=True) + 1e-9)
for probe in ("murder", "school"):
    if probe not in index:
        continue
    sims = norm @ norm[index[probe]]
    near = [keep[j] for j in np.argsort(-sims) if keep[j] != probe][:6]
    print("\nwords whose company looks like %r's: %s" % (probe, ", ".join(near)))

print("\nThis already works, and it has two problems: the matrix is %s numbers, and raw"
      % "{:,}".format(len(keep) ** 2))
print("counts are dominated by whichever words are simply frequent. The next script fixes both.")
