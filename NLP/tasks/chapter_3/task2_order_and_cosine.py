# USAGE
# python3 task2_order_and_cosine.py
#
# NLP chapter 3, task 2 - what counting throws away, and how to get some of it back
# Fill in the TODOs. The worked answer is in solutions/task2_order_and_cosine.py.

import os
import sys

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

A, B = "Dog bites man.", "Man bites dog."
DOCS = [A, B]

# ------------------- 1. Unigrams -------------------
# TODO 1: vectorise both sentences with CountVectorizer and compute the cosine between them.
cos_uni = None

# ------------------- 2. Bigrams -------------------
# TODO 2: do it again with ngram_range=(1, 2).
cos_bi = None

print("cos with unigrams        :", cos_uni)
print("cos with unigrams+bigrams:", cos_bi)

# ------------------- 3. The checks -------------------
if cos_uni is None or cos_bi is None:
    print("\nfill in the TODOs above and these checks will run")
else:
    assert abs(cos_uni - 1.0) < 1e-9, "under plain counting these two should be identical"
    assert cos_bi < 0.99, "with bigrams they should no longer be the same point"
    print("\nbigrams separated them: %.3f -> %.3f" % (cos_uni, cos_bi))

# TODO 4: print the bigram vocabulary and point out, in a comment, which two features
#         are doing the separating.
