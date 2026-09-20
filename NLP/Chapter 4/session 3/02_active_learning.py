# USAGE
# python3 02_active_learning.py
# python3 02_active_learning.py --rounds 10
#
# Same label budget, two ways of spending it: at random, or on what the model is least
# sure about.

import argparse
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-r", "--rounds", type=int, default=8)
ap.add_argument("-b", "--batch", type=int, default=40, help="labels bought per round")
args = vars(ap.parse_args())

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)


def run(strategy, start=40, seed=0):
    rng = np.random.default_rng(seed)
    order = list(range(len(Xtr)))
    rng.shuffle(order)
    chosen, rest = order[:start], order[start:]
    curve = []
    for _ in range(args["rounds"]):
        vec = TfidfVectorizer(min_df=1, sublinear_tf=True)
        clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform([Xtr[i] for i in chosen]),
                                                    [ytr[i] for i in chosen])
        curve.append((len(chosen), clf.score(vec.transform(Xte), yte)))
        if not rest:
            break
        if strategy == "random":
            pick = rest[:args["batch"]]
        else:
            p = clf.predict_proba(vec.transform([Xtr[i] for i in rest]))
            sorted_p = np.sort(p, axis=1)
            margin = sorted_p[:, -1] - sorted_p[:, -2]       # small margin = unsure
            pick = [rest[i] for i in np.argsort(margin)[:args["batch"]]]
        chosen += pick
        rest = [i for i in rest if i not in set(pick)]
    return curve


random_curve = run("random")
active_curve = run("uncertainty")

print("%s, buying %d labels per round\n" % (tier, args["batch"]))
print("%-10s %-14s %-14s %s" % ("labels", "random", "uncertainty", "difference"))
for (n, r), (_, a) in zip(random_curve, active_curve):
    print("%-10d %-14.1f %-14.1f %+.1f" % (n, 100 * r, 100 * a, 100 * (a - r)))

final = 100 * (active_curve[-1][1] - random_curve[-1][1])
print("\nAt %d labels, uncertainty sampling is %+.1f points ahead." % (active_curve[-1][0], final))
print("It works because most documents are easy and teach the model nothing. The ones near")
print("the boundary are where the information is.")
print("\nThe catch: your labelled set is now biased towards hard cases, so it is no longer a")
print("fair sample of your data. Keep a separate random test set, always.")
