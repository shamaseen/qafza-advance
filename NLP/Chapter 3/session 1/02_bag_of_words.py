# USAGE
# python3 02_bag_of_words.py
#
# Counting instead of flagging, and the thing counting throws away.

import os
import sys

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

DOCS = ND.TOY
vec = CountVectorizer()
X = vec.fit_transform(DOCS).toarray()
vocab = list(vec.get_feature_names_out())

print("     " + " ".join("%-7s" % w for w in vocab))
for i, (row, doc) in enumerate(zip(X, DOCS), 1):
    print("  %d  " % i + " ".join("%-7d" % v for v in row) + "   %s" % doc)

# ------------------- Similarity is an angle -------------------
sim = cosine_similarity(X)
print("\ncosine similarity between the documents:")
print("      " + " ".join("%-7d" % i for i in range(1, len(DOCS) + 1)))
for i, row in enumerate(sim, 1):
    print("  %d   " % i + " ".join("%-7.2f" % v for v in row))

print("\ncos(D1, D2) = %.3f" % sim[0, 1])
print("D1 is %r and D2 is %r." % (DOCS[0], DOCS[1]))
assert abs(sim[0, 1] - 1.0) < 1e-9, "these two should be identical under bag of words"
print("Under counting they are the same document. Word order is not in this representation.")

# ------------------- Why cosine and not distance -------------------
long_doc = " ".join([DOCS[0]] * 5)
both = CountVectorizer().fit([DOCS[0], long_doc])
V = both.transform([DOCS[0], long_doc]).toarray()
import numpy as np

print("\nthe same sentence, repeated five times:")
print("  euclidean distance : %.2f  (they look far apart)" % np.linalg.norm(V[0] - V[1]))
print("  cosine similarity  : %.2f  (they point the same way)" % cosine_similarity(V)[0, 1])
print("That is why text uses the angle: it ignores how long the document is.")
