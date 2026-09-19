# USAGE
# python3 solutions/task2_order_and_cosine.py
#
# NLP chapter 3, task 2 - the worked answer.

import os
import sys

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

A, B = "Dog bites man.", "Man bites dog."
DOCS = [A, B]

# ------------------- 1. Unigrams -------------------
uni = CountVectorizer()
Xu = uni.fit_transform(DOCS)
cos_uni = float(cosine_similarity(Xu)[0, 1])

# ------------------- 2. Bigrams -------------------
bi = CountVectorizer(ngram_range=(1, 2))
Xb = bi.fit_transform(DOCS)
cos_bi = float(cosine_similarity(Xb)[0, 1])

print("cos with unigrams        : %.3f" % cos_uni)
print("cos with unigrams+bigrams: %.3f" % cos_bi)

# ------------------- 3. The checks -------------------
assert abs(cos_uni - 1.0) < 1e-9, "under plain counting these two should be identical"
assert cos_bi < 0.99, "with bigrams they should no longer be the same point"
print("\nbigrams separated them: %.3f -> %.3f" % (cos_uni, cos_bi))

# ------------------- 4. What is doing the separating -------------------
print("\nunigram features:", list(uni.get_feature_names_out()))
print("bigram features :", list(bi.get_feature_names_out()))
only_a = [f for f, v in zip(bi.get_feature_names_out(), Xb.toarray()[0]) if v and " " in f]
only_b = [f for f, v in zip(bi.get_feature_names_out(), Xb.toarray()[1]) if v and " " in f]
print("\nin A only:", [f for f in only_a if f not in only_b])
print("in B only:", [f for f in only_b if f not in only_a])
# 'dog bites' and 'bites man' appear in A; 'man bites' and 'bites dog' appear in B.
# The unigram counts are identical, so the whole difference lives in those four
# features - which is exactly as much word order as a bag of bigrams can hold.
