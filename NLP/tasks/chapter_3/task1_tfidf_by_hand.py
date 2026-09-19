# USAGE
# python3 task1_tfidf_by_hand.py
#
# NLP chapter 3, task 1 - TF-IDF from the definition
# Fill in the TODOs. The worked answer is in solutions/task1_tfidf_by_hand.py.
#
# Build the matrix yourself and check it against sklearn. Getting to 1e-12 means you
# have the same definition they do, smoothing and normalisation included.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

DOCS = ND.TOY
counts = CountVectorizer().fit_transform(DOCS).toarray()
vocab = list(CountVectorizer().fit(DOCS).get_feature_names_out())
N = len(DOCS)
print("vocabulary:", vocab)

# ------------------- 1. Document frequency -------------------
# TODO 1: for each word, in how many documents does it appear at least once?
df = np.zeros(len(vocab))

# ------------------- 2. The idf weight -------------------
# TODO 2: sklearn's smoothed idf is log((1 + N) / (1 + df)) + 1.
idf = np.zeros(len(vocab))

# ------------------- 3. Multiply and normalise -------------------
# TODO 3: multiply the counts by idf, then divide each row by its own L2 norm.
hand = np.zeros_like(counts, dtype=float)

# ------------------- 4. The check -------------------
sk = TfidfVectorizer().fit_transform(DOCS).toarray()
if not df.any():
    print("\nfill in the TODOs above and this check will run")
    print("sklearn's first row, for reference:", np.round(sk[0], 3))
else:
    diff = np.abs(hand - sk).max()
    print("\nmax |hand - TfidfVectorizer| = %.2e" % diff)
    assert diff < 1e-12, "your TF-IDF does not match sklearn's"
    print("identical to twelve decimal places")

# TODO 5: print the idf of the word that appears in every document and the idf of one
#         that appears in a single document, and say in a comment which gets more weight.
