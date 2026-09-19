# USAGE
# python3 solutions/task3_ppmi_svd.py
#
# NLP chapter 3, task 3 - the worked answer.

import os
import sys
from collections import Counter

import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

texts, _, tier = ND.movie_reviews(200)
tokens = [w.lower() for t in texts for w in word_tokenize(t) if w.isalpha()]
freq = Counter(tokens)
STOP = set(stopwords.words("english"))
keep = [w for w, _ in freq.most_common(2600) if w not in STOP][:2000]
index = {w: i for i, w in enumerate(keep)}
print("corpus %s: %s tokens, %s words kept" % (tier, "{:,}".format(len(tokens)), "{:,}".format(len(keep))))

# ------------------- 1. Count the company -------------------
CO = np.zeros((len(keep), len(keep)), np.float32)
ids = [index.get(w, -1) for w in tokens]
for pos, wid in enumerate(ids):
    if wid < 0:
        continue
    for off in range(1, 5):
        for other in (pos - off, pos + off):
            if 0 <= other < len(ids) and ids[other] >= 0:
                CO[wid, ids[other]] += 1

# ------------------- 2. PPMI -------------------
total = CO.sum()
row = CO.sum(1, keepdims=True)
col = CO.sum(0, keepdims=True)
with np.errstate(divide="ignore", invalid="ignore"):
    pmi = np.log((CO * total) / (row * col + 1e-9) + 1e-12)
PPMI = np.maximum(pmi, 0)
print("counts %.1f%% non-zero -> PPMI %.1f%% non-zero" % (100 * (CO > 0).mean(), 100 * (PPMI > 0).mean()))

# ------------------- 3. Compress -------------------
svd = TruncatedSVD(n_components=50, random_state=0)
E = svd.fit_transform(PPMI)
print("%s x %s -> %s x %d, %.0f%% of the variance kept"
      % ("{:,}".format(len(keep)), "{:,}".format(len(keep)), "{:,}".format(len(keep)),
         E.shape[1], 100 * svd.explained_variance_ratio_.sum()))


# ------------------- 4. The checks -------------------
def cos(a, b):
    va, vb = E[index[a]], E[index[b]]
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))


for a, b, c in (("murder", "mystery", "school"), ("school", "student", "murder")):
    if all(w in index for w in (a, b, c)):
        print("cos(%s, %s) = %.3f   cos(%s, %s) = %.3f" % (a, b, cos(a, b), a, c, cos(a, c)))
        assert cos(a, b) > cos(a, c), "%r should be closer to %r than to %r" % (a, b, c)
print("\nwords that keep the same company came out close together")

# more components reconstruct the original matrix better, always
errors = []
for k in (10, 25, 50):
    s = TruncatedSVD(n_components=k, random_state=0)
    Z = s.fit_transform(PPMI)
    errors.append(float(np.linalg.norm(PPMI - Z @ s.components_)))
print("reconstruction error at k=10, 25, 50: %s" % ", ".join("%.0f" % e for e in errors))
assert errors[0] > errors[1] > errors[2], "more components must reconstruct better"


# ------------------- 5. Neighbours -------------------
def near(word, n=5):
    v = E[index[word]]
    sims = E @ v / (np.linalg.norm(E, axis=1) * np.linalg.norm(v) + 1e-9)
    return [keep[j] for j in np.argsort(-sims) if keep[j] != word][:n]


for probe in ("murder", "school", "alien"):
    if probe in index:
        print("%-8s %s" % (probe, ", ".join(near(probe))))
# No training loop anywhere in this file. Counting, a logarithm and one matrix
# factorisation are enough to put related words near each other - which is worth
# remembering before reaching for something that needs a GPU.
