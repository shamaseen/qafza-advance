# USAGE
# python3 02_ppmi_svd.py
#
# Turn co-occurrence counts into PPMI, then compress with SVD. The result is a dense
# word vector, built by counting rather than by training.

import os
import sys
from collections import Counter

import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, _, tier = ND.movie_reviews(200)
tokens = [w.lower() for t in texts for w in word_tokenize(t) if w.isalpha()]
freq = Counter(tokens)
STOP = set(stopwords.words("english"))
keep = [w for w, _ in freq.most_common(2600) if w not in STOP][:2000]
index = {w: i for i, w in enumerate(keep)}
ids = [index.get(w, -1) for w in tokens]

CO = np.zeros((len(keep), len(keep)), np.float32)
for pos, wid in enumerate(ids):
    if wid < 0:
        continue
    for off in range(1, 5):
        for other in (pos - off, pos + off):
            if 0 <= other < len(ids) and ids[other] >= 0:
                CO[wid, ids[other]] += 1

# ------------------- PPMI -------------------
total = CO.sum()
row = CO.sum(1, keepdims=True)
col = CO.sum(0, keepdims=True)
with np.errstate(divide="ignore", invalid="ignore"):
    pmi = np.log((CO * total) / (row * col + 1e-9) + 1e-12)
PPMI = np.maximum(pmi, 0)
print("PPMI = max(0, log( p(a,b) / p(a)p(b) ))")
print("  raw counts  : %.1f%% non-zero, largest %d" % (100 * (CO > 0).mean(), CO.max()))
print("  after PPMI  : %.1f%% non-zero, largest %.2f" % (100 * (PPMI > 0).mean(), PPMI.max()))

# ------------------- SVD -------------------
svd = TruncatedSVD(n_components=50, random_state=0)
E = svd.fit_transform(PPMI)
print("\n%s x %s  ->  %s x %d, keeping %.0f%% of the variance"
      % ("{:,}".format(len(keep)), "{:,}".format(len(keep)), "{:,}".format(len(keep)),
         E.shape[1], 100 * svd.explained_variance_ratio_.sum()))


def near(mat, word, n=6):
    v = mat[index[word]]
    sims = mat @ v / (np.linalg.norm(mat, axis=1) * np.linalg.norm(v) + 1e-9)
    return [(keep[j], float(sims[j])) for j in np.argsort(-sims) if keep[j] != word][:n]


for probe in ("murder", "school", "alien", "war"):
    if probe in index:
        print("\n%-8s %s" % (probe, ", ".join("%s %.2f" % t for t in near(E, probe))))

print("\nFifty numbers per word, no training loop, and the neighbours are topical.")
print("This is the counting route to word vectors; the next script trains them instead.")
