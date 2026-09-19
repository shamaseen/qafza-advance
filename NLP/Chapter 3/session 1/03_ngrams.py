# USAGE
# python3 03_ngrams.py
# python3 03_ngrams.py --n 3
#
# Counting pairs of words puts a little of the order back, and costs you a much bigger
# vocabulary. Measure both before you decide.

import argparse
import os
import sys

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import cross_val_score
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-n", "--n", type=int, default=2, help="the largest n to use")
args = vars(ap.parse_args())

DOCS = ND.TOY

# ------------------- On the toy corpus -------------------
for n in range(1, args["n"] + 1):
    v = CountVectorizer(ngram_range=(1, n))
    X = v.fit_transform(DOCS).toarray()
    sim = cosine_similarity(X)[0, 1]
    print("1..%d grams: %3d features   cos(D1, D2) = %.3f" % (n, X.shape[1], sim))
    if n == 2:
        print("           ", list(v.get_feature_names_out()))

# ------------------- On real text: does it help? -------------------
texts, labels, tier = ND.movie_reviews(200)
print("\non %s, five-fold cross-validation:" % tier)
for n in range(1, args["n"] + 1):
    v = CountVectorizer(ngram_range=(1, n), min_df=2)
    X = v.fit_transform(texts)
    acc = float(np.mean(cross_val_score(LogisticRegression(max_iter=1000), X, labels, cv=5)))
    print("  1..%d grams  %8s features   %.1f%%" % (n, "{:,}".format(X.shape[1]), 100 * acc))

print("\nBigrams usually buy a point or two and double the vocabulary. Trigrams rarely pay for")
print("themselves on a small corpus: most of them appear once and the model cannot learn from them.")
