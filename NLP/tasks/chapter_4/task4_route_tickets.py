# USAGE
# python3 task4_route_tickets.py
#
# NLP chapter 4, task 4 - ship it behind a confidence threshold
# Fill in the TODOs. The worked answer is in solutions/task4_route_tickets.py.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
Vte = vec.transform(Xte)
pred = clf.predict(Vte)

# ------------------- 1. Confidence -------------------
# TODO 1: get the model's confidence in each prediction - the largest class probability.
confidence = np.zeros(len(yte))

# ------------------- 2. The trade-off -------------------
# TODO 2: for thresholds 0.0, 0.1, ... 0.9, work out what share of the queue the model
#         would answer (coverage) and how accurate it is on just those documents.
rows = []          # (threshold, coverage, accuracy)

for t, cov, acc in rows:
    print("threshold %.2f   routed %5.1f%%   accuracy %5.1f%%" % (t, 100 * cov, 100 * acc))

# ------------------- 3. The check -------------------
if not rows:
    print("fill in the TODOs above and this check will run")
else:
    good = [r for r in rows if r[2] >= 0.95 and r[1] >= 0.50]
    assert good, ("find a threshold that holds 95%% accuracy on at least half the queue - "
                  "the best you have is %.1f%% accuracy at %.0f%% coverage"
                  % (100 * max(r[2] for r in rows), 100 * max(r[1] for r in rows)))
    t, cov, acc = good[0]
    print("\nat threshold %.2f: %.0f%% of the queue at %.1f%% accuracy" % (t, 100 * cov, 100 * acc))

# TODO 3: write, in one sentence, what you would tell the person who owns this queue.
