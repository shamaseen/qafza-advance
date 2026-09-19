# USAGE
# python3 solutions/task1_tfidf_by_hand.py
#
# NLP chapter 3, task 1 - the worked answer.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

DOCS = ND.TOY
counts = CountVectorizer().fit_transform(DOCS).toarray()
vocab = list(CountVectorizer().fit(DOCS).get_feature_names_out())
N = len(DOCS)
print("vocabulary:", vocab)

# ------------------- 1. Document frequency -------------------
df = (counts > 0).sum(axis=0)

# ------------------- 2. The idf weight -------------------
idf = np.log((1 + N) / (1 + df)) + 1

# ------------------- 3. Multiply and normalise -------------------
weighted = counts * idf
hand = weighted / np.linalg.norm(weighted, axis=1, keepdims=True)

# ------------------- 4. The check -------------------
sk = TfidfVectorizer().fit_transform(DOCS).toarray()
diff = np.abs(hand - sk).max()
print("\nmax |hand - TfidfVectorizer| = %.2e" % diff)
assert diff < 1e-12, "your TF-IDF does not match sklearn's"
print("identical to twelve decimal places")

# ------------------- 5. Who gets the weight -------------------
print("\n%-8s %-4s %s" % ("word", "df", "idf"))
for w, d, i in zip(vocab, df, idf):
    print("%-8s %-4d %.4f" % (w, d, i))
common = vocab[int(np.argmax(df))]
rare = vocab[int(np.argmin(df))]
print("\n%r is in %d documents and gets idf %.3f" % (common, df.max(), idf[np.argmax(df)]))
print("%r is in %d and gets idf %.3f" % (rare, df.min(), idf[np.argmin(df)]))
assert idf[np.argmin(df)] > idf[np.argmax(df)], "rarer words must get more weight"
# The rare word wins, which is the whole point: a word that appears everywhere cannot
# tell two documents apart, so TF-IDF gives it almost no say. The +1s are smoothing,
# so that a word appearing in every document gets idf 1.0 rather than 0 and does not
# disappear entirely.
