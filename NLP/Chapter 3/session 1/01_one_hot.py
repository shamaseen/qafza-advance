# USAGE
# python3 01_one_hot.py
#
# One column per word. The simplest representation there is, and the one every later
# chapter is trying to improve on.

import os
import sys

from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

DOCS = ND.TOY

# ------------------- The vocabulary -------------------
vec = CountVectorizer(binary=True)
X = vec.fit_transform(DOCS).toarray()
vocab = list(vec.get_feature_names_out())
print("documents:")
for i, d in enumerate(DOCS, 1):
    print("  %d  %s" % (i, d))
print("\nvocabulary (%d words): %s" % (len(vocab), vocab))

# ------------------- One row per document -------------------
print("\n     " + " ".join("%-7s" % w for w in vocab))
for i, row in enumerate(X, 1):
    print("  %d  " % i + " ".join("%-7d" % v for v in row))

# ------------------- What it costs on real text -------------------
texts, _, tier = ND.movie_reviews(100)
big = CountVectorizer(binary=True).fit_transform(texts)
print("\non %s: %s documents, %s words in the vocabulary"
      % (tier, "{:,}".format(big.shape[0]), "{:,}".format(big.shape[1])))
print("one document uses %s of them (%.2f%%)" % ("{:,}".format(big[0].nnz), 100 * big[0].nnz / big.shape[1]))
print("dense that matrix would be %.0f MB; sparse it is %.1f MB"
      % (big.shape[0] * big.shape[1] * 8 / 1e6, (big.data.nbytes + big.indices.nbytes) / 1e6))

# ------------------- The two problems -------------------
print("\nTwo things are wrong with this representation, and the rest of the chapter fixes them:")
print("  1. every pair of words is equally far apart: 'good' is no closer to 'great' than to 'tractor'")
print("  2. a word the vocabulary has never seen has no column at all, so it contributes nothing")
