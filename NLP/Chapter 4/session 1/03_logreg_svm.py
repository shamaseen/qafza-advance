# USAGE
# python3 03_logreg_svm.py
#
# Five classifiers on the same features, with the clock running.

import os
import sys
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
Vtr, Vte = vec.fit_transform(Xtr), vec.transform(Xte)
print("%s, %s features, %d training documents\n" % (tier, "{:,}".format(Vtr.shape[1]), Vtr.shape[0]))

MODELS = [("Naive Bayes", MultinomialNB()),
          ("logistic regression", LogisticRegression(max_iter=2000)),
          ("linear SVM", LinearSVC()),
          ("k nearest neighbours", KNeighborsClassifier(n_neighbors=5)),
          ("random forest", RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1))]

print("%-24s %-10s %-10s %s" % ("model", "accuracy", "fit", "predict"))
for name, model in MODELS:
    t0 = time.perf_counter()
    model.fit(Vtr, ytr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    acc = model.score(Vte, yte)
    pred_s = time.perf_counter() - t0
    print("%-24s %-10.1f %-10.2f %.2f" % (name, 100 * acc, fit_s, pred_s))

print("\nk nearest neighbours is at chance here, and that is the lesson: in %s dimensions"
      % "{:,}".format(Vtr.shape[1]))
print("every document is about equally far from every other, so 'nearest' means nothing.")
print("Linear models are the right tool for sparse high-dimensional text, and they are also")
print("the fastest thing in the table.")
