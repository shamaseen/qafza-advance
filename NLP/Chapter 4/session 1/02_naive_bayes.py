# USAGE
# python3 02_naive_bayes.py
#
# Naive Bayes worked out by hand for one document, then checked against sklearn.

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
print("corpus %s, %d classes, %s features" % (tier, len(names), "{:,}".format(Vtr.shape[1])))
print("accuracy: %.1f%%" % (100 * nb.score(Vte, yte)))

# ------------------- One document, by hand -------------------
i = 3
doc = Vte[i]
log_prior = nb.class_log_prior_          # log P(class)
log_lik = nb.feature_log_prob_           # log P(word | class)
hand = np.asarray(log_prior + doc @ log_lik.T).ravel()

print("\nfor one test document:")
for k, name in enumerate(names):
    print("  %-26s log prior %7.3f  + words %9.1f  = %9.1f"
          % (name, log_prior[k], hand[k] - log_prior[k], hand[k]))
print("\nthe winner is %r, and the truth is %r" % (names[int(np.argmax(hand))], names[yte[i]]))

# ------------------- Against sklearn -------------------
sk = nb.predict_log_proba(Vte[i])[0]
gap = np.abs((hand - hand.max()) - (sk - sk.max())).max()
print("\nmax difference from MultinomialNB, once both are normalised: %.2e" % gap)
assert gap < 1e-9, "the hand arithmetic and sklearn disagree"
print("identical")

# ------------------- Why smoothing exists -------------------
words = vec.get_feature_names_out()
counts_per_class = np.exp(nb.feature_log_prob_)
rare = np.argsort(counts_per_class[0])[:1]
print("\nalpha=1 adds one to every count. Without it, a single word never seen in a class")
print("would make P(class | document) exactly zero, whatever the other %s words said."
      % "{:,}".format(Vtr.shape[1]))
