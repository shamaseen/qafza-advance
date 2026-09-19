# USAGE
# python3 04_tfidf_by_hand.py
#
# TF-IDF worked out in five steps, then checked against TfidfVectorizer. If the two
# disagree by more than a rounding error, this script fails.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

DOCS = ND.TOY
vocab_vec = CountVectorizer().fit(DOCS)
vocab = list(vocab_vec.get_feature_names_out())
counts = vocab_vec.transform(DOCS).toarray()
N = len(DOCS)

def show(title, matrix, fmt="%6.2f"):
    print("\n%s" % title)
    print("        " + " ".join("%-7s" % w for w in vocab))
    for i, row in enumerate(matrix, 1):
        print("  D%d    " % i + " ".join(fmt % v for v in row))

# ------------------- 1. Counts -------------------
show("1. the counts", counts, "%-7d")

# ------------------- 2. Document frequency -------------------
df = (counts > 0).sum(axis=0)
print("\n2. document frequency (in how many of the %d documents each word appears)" % N)
print("        " + " ".join("%-7s" % w for w in vocab))
print("        " + " ".join("%-7d" % v for v in df))

# ------------------- 3. The idf weight -------------------
idf = np.log((1 + N) / (1 + df)) + 1
print("\n3. idf = log((1 + N) / (1 + df)) + 1      (this is sklearn's smoothed variant)")
print("        " + " ".join("%-7s" % w for w in vocab))
print("        " + " ".join("%-7.3f" % v for v in idf))

# ------------------- 4. Multiply -------------------
weighted = counts * idf
show("4. count x idf", weighted)

# ------------------- 5. Normalise each row -------------------
norms = np.linalg.norm(weighted, axis=1, keepdims=True)
hand = weighted / norms
show("5. each row divided by its own length (L2)", hand)

# ------------------- The check -------------------
sk = TfidfVectorizer().fit_transform(DOCS).toarray()
diff = np.abs(hand - sk).max()
print("\nmax |hand - TfidfVectorizer| = %.2e" % diff)
assert diff < 1e-12, "the hand arithmetic and sklearn disagree"
print("identical to twelve decimal places")

print("\nWhat it means: a word scores high here when it is frequent in this document and")
print("rare in the others. 'bites' is in %d of %d documents, so its idf is %.3f;"
      % (df[vocab.index("bites")], N, idf[vocab.index("bites")]))
print("'food' is in %d, so its idf is %.3f." % (df[vocab.index("food")], idf[vocab.index("food")]))
