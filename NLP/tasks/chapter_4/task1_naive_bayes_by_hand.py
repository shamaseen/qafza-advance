# USAGE
# python3 task1_naive_bayes_by_hand.py
#
# NLP chapter 4, task 1 - Naive Bayes from the definition
# Fill in the TODOs. The worked answer is in solutions/task1_naive_bayes_by_hand.py.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = CountVectorizer(min_df=2)
Vtr, Vte = vec.fit_transform(Xtr), vec.transform(Xte)
nb = MultinomialNB(alpha=1.0).fit(Vtr, ytr)
print("%s, %d classes, %s features" % (tier, len(names), "{:,}".format(Vtr.shape[1])))

DOC = 3
doc = Vte[DOC]

# ------------------- 1. Score every class by hand -------------------
# TODO 1: for each class, add its log prior to the sum over words of
#         count(word) * log P(word | class). nb.class_log_prior_ and
#         nb.feature_log_prob_ are the two arrays you need, and the sum is a dot product.
hand = np.zeros(len(names))

for k, name in enumerate(names):
    print("  %-26s %.2f" % (name, hand[k]))

# ------------------- 2. The check -------------------
sk = nb.predict_log_proba(Vte[DOC])[0]
if not hand.any():
    print("\nfill in TODO 1 above and this check will run")
else:
    gap = np.abs((hand - hand.max()) - (sk - sk.max())).max()
    print("\nmax difference from MultinomialNB: %.2e" % gap)
    assert gap < 1e-9, "your scores and sklearn's do not match"
    assert int(np.argmax(hand)) == int(np.argmax(sk)), "you picked a different class"
    print("identical, and the same winner")

# TODO 3: print the five words in this document that push hardest towards the winning
#         class, and say in a comment what 'naive' is referring to.
