# USAGE
# python3 solutions/task4_route_tickets.py
#
# NLP chapter 4, task 4 - the worked answer.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
Vte = vec.transform(Xte)
pred = clf.predict(Vte)

# ------------------- 1. Confidence -------------------
confidence = clf.predict_proba(Vte).max(axis=1)

# ------------------- 2. The trade-off -------------------
rows = []
for t in np.arange(0.0, 1.0, 0.1):
    keep = confidence >= t
    if keep.sum() < 10:
        continue
    rows.append((float(t), float(keep.mean()), accuracy_score(np.array(yte)[keep], pred[keep])))

for t, cov, acc in rows:
    print("threshold %.2f   routed %5.1f%%   accuracy %5.1f%%" % (t, 100 * cov, 100 * acc))

# ------------------- 3. The check -------------------
if not rows:
    print("\nthis queue is too small to route: every threshold left fewer than ten tickets")
    print("to measure. Fetch the real corpus (sklearn's 20 newsgroups) and run it again.")
    raise SystemExit(0)
good = [r for r in rows if r[2] >= 0.95 and r[1] >= 0.50]
assert good, ("find a threshold that holds 95%% accuracy on at least half the queue - "
              "the best you have is %.1f%% accuracy at %.0f%% coverage"
              % (100 * max(r[2] for r in rows), 100 * max(r[1] for r in rows)))
t, cov, acc = good[0]
print("\nat threshold %.2f: %.0f%% of the queue at %.1f%% accuracy" % (t, 100 * cov, 100 * acc))

# ------------------- 4. What you tell the queue owner -------------------
print("\nWhat to say: \"It will route %.0f%% of tickets on its own and get %.0f%% of those right;"
      % (100 * cov, 100 * acc))
print("the remaining %.0f%% come to your team as they do today, and we review the threshold"
      % (100 * (1 - cov)))
print("monthly.\" Not \"the model is %.0f%% accurate\", which promises something different."
      % (100 * rows[0][2]))
