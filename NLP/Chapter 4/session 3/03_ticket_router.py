# USAGE
# python3 03_ticket_router.py
# python3 03_ticket_router.py --target 0.99
#
# The case study: route a ticket automatically when the model is confident, and send the
# rest to a person. The table this prints is what you take to the person paying for it.

import argparse
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-t", "--target", type=float, default=0.95, help="accuracy you have to hold")
args = vars(ap.parse_args())

texts, labels, names, tier = ND.newsgroups(subset="train")
short = [n.split(".")[-1] for n in names]
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
Vte = vec.transform(Xte)
pred = clf.predict(Vte)
prob = clf.predict_proba(Vte).max(axis=1)

print("queue: %s, %d kinds of ticket, %d tickets in the test period\n" % (tier, len(names), len(yte)))
print("%-12s %-14s %-14s %s" % ("threshold", "routed", "accuracy", "escalated to a human"))
rows = []
for t in np.arange(0.0, 1.0, 0.05):
    keep = prob >= t
    if keep.sum() < 10:
        break
    acc = accuracy_score(np.array(yte)[keep], pred[keep])
    rows.append((t, keep.mean(), acc))
    print("%-12.2f %-14s %-14.1f %s"
          % (t, "%.0f%%" % (100 * keep.mean()), 100 * acc, "%.0f%%" % (100 * (1 - keep.mean()))))

good = [r for r in rows if r[2] >= args["target"]]
print()
if good:
    t, coverage, acc = good[0]
    print("To hold %.0f%% accuracy, set the threshold at %.2f." % (100 * args["target"], t))
    print("The model then answers %.0f%% of the queue, and %.0f%% goes to a person."
          % (100 * coverage, 100 * (1 - coverage)))
    print("\nThat is the number to quote: not '%.1f%% accurate', but '%.0f%% of tickets handled"
          % (100 * rows[0][2], 100 * coverage))
    print("automatically at %.0f%% accuracy, the rest escalated'." % (100 * acc))
else:
    print("No threshold reaches %.0f%% on this split. Either improve the model, or agree a"
          % (100 * args["target"]))
    print("lower target with whoever owns the queue - that is a conversation, not a bug.")
