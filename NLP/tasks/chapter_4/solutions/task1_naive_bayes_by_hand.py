# USAGE
# python3 solutions/task1_naive_bayes_by_hand.py
#
# NLP chapter 4, task 1 - the worked answer.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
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
hand = np.asarray(nb.class_log_prior_ + doc @ nb.feature_log_prob_.T).ravel()
for k, name in enumerate(names):
    print("  %-26s %.2f" % (name, hand[k]))

# ------------------- 2. The check -------------------
sk = nb.predict_log_proba(Vte[DOC])[0]
gap = np.abs((hand - hand.max()) - (sk - sk.max())).max()
print("\nmax difference from MultinomialNB: %.2e" % gap)
assert gap < 1e-9, "your scores and sklearn's do not match"
assert int(np.argmax(hand)) == int(np.argmax(sk)), "you picked a different class"
print("identical, and the same winner: %s (truth %s)" % (names[int(np.argmax(hand))], names[yte[DOC]]))

# ------------------- 3. Which words did the work -------------------
words = vec.get_feature_names_out()
winner = int(np.argmax(hand))
present = doc.toarray()[0].nonzero()[0]
lift = [(words[j], int(doc[0, j]),
         float(nb.feature_log_prob_[winner, j] - nb.feature_log_prob_.mean(0)[j])) for j in present]
lift.sort(key=lambda t: -t[1] * t[2])
print("\nwords pushing hardest towards %s:" % names[winner])
for w, count, l in lift[:5]:
    print("  %-16s appears %d time(s), log-odds lift %+.2f" % (w, count, l))

# 'Naive' refers to the independence assumption: it multiplies P(word | class) for every
# word as if the words were drawn independently. They obviously are not - 'new' and
# 'york' travel together - so the probabilities it produces are badly calibrated. The
# *ranking* survives anyway, which is why a wrong model is still a useful classifier.
