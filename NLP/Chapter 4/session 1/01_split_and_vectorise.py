# USAGE
# python3 01_split_and_vectorise.py
#
# The four lines every text classifier starts with, and the one mistake that makes your
# reported score a lie.

import os
import sys

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
print("corpus :", tier)
print("classes:", names)
print("counts :", {names[i]: labels.count(i) for i in range(len(names))})

# ------------------- Split first, always -------------------
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("\ntrain %d, test %d  (stratified, so the class balance survives the split)" % (len(Xtr), len(Xte)))

# ------------------- Fit on train, transform test -------------------
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
Vtr = vec.fit_transform(Xtr)      # learns the vocabulary and the idf weights
Vte = vec.transform(Xte)          # uses them, unchanged
print("features: %s" % "{:,}".format(Vtr.shape[1]))
print("matrix  : %s, %.2f%% non-zero" % (Vtr.shape, 100 * Vtr.nnz / (Vtr.shape[0] * Vtr.shape[1])))

# ------------------- The baseline, before anything else -------------------
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
print("\nbaseline: %.1f%%" % (100 * dummy.score(Xte, yte)))
clf = LogisticRegression(max_iter=2000).fit(Vtr, ytr)
print("model   : %.1f%%" % (100 * clf.score(Vte, yte)))

# ------------------- What leaking looks like -------------------
leaky = TfidfVectorizer(min_df=2, sublinear_tf=True)
all_v = leaky.fit_transform(texts)                      # fitted on everything: wrong
n_tr = len(Xtr)
leak_clf = LogisticRegression(max_iter=2000).fit(all_v[:n_tr], labels[:n_tr])
print("\nif you fit the vectoriser on all the data: %.1f%% (and %s features instead of %s)"
      % (100 * leak_clf.score(all_v[n_tr:], labels[n_tr:]),
         "{:,}".format(all_v.shape[1]), "{:,}".format(Vtr.shape[1])))
print("The number moves, and every word in the test set is in the vocabulary. In production")
print("it will not be, so that score is not a prediction of anything.")
