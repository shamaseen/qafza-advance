# USAGE
# python3 03_handcrafted_features.py
#
# Features you write yourself, next to the ones a vectoriser makes. Sometimes the six
# numbers you can explain are worth more than the ten thousand you cannot.

import os
import re
import sys

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, tier = ND.movie_reviews(200)

# ------------------- Six features you can explain to anyone -------------------
EXCLAIM = re.compile(r"!")
QUESTION = re.compile(r"\?")
UPPER = re.compile(r"\b[A-Z]{2,}\b")
NEGATION = re.compile(r"\b(not|no|never|n't)\b", re.I)


def handcrafted(doc):
    words = doc.split()
    return [len(words),
            np.mean([len(w) for w in words]) if words else 0,
            len(EXCLAIM.findall(doc)),
            len(QUESTION.findall(doc)),
            len(UPPER.findall(doc)),
            len(NEGATION.findall(doc))]


NAMES = ["words", "mean word length", "exclamation marks", "question marks",
         "SHOUTED words", "negations"]
H = np.array([handcrafted(t) for t in texts])
print("six handcrafted features, on %s:" % tier)
for i, name in enumerate(NAMES):
    pos = H[np.array(labels) == 1, i].mean()
    neg = H[np.array(labels) == 0, i].mean()
    print("  %-20s positive %8.2f   negative %8.2f   difference %+.2f" % (name, pos, neg, pos - neg))

# ------------------- Are they worth anything? -------------------
def score(name, X):
    acc = float(np.mean(cross_val_score(LogisticRegression(max_iter=2000), X, labels, cv=5)))
    print("  %-30s %.1f%%" % (name, 100 * acc))
    return acc


print("\nfive-fold cross-validation:")
tfidf = TfidfVectorizer(min_df=2)
X = tfidf.fit_transform(texts)
a_hand = score("the six features alone", H)
a_tfidf = score("TF-IDF alone", X)
a_both = score("both together", hstack([X, csr_matrix(H / (H.max(axis=0) + 1e-9))]))

print("\nThe six alone are barely above guessing, and that is the honest answer: length and")
print("punctuation do not tell you whether a review is positive.")
print("Added to TF-IDF they moved the score by %+.1f points." % (100 * (a_both - a_tfidf)))
print("\nHandcrafted features earn their place when they encode something the text does not")
print("say out loud: who wrote it, how long ago, which queue it arrived in.")
