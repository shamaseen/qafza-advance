# USAGE
# python3 01_learning_curve.py
#
# How many labels do you actually need? Measure it before you commission ten thousand.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)

BUDGETS = [25, 50, 100, 250, 500, 1000, len(Xtr)]
print("%s, %d classes\n" % (tier, len(names)))
print("%-10s %-12s %s" % ("labels", "accuracy", "gain over the previous budget"))
previous = None
for n in BUDGETS:
    vec = TfidfVectorizer(min_df=1, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr[:n]), ytr[:n])
    acc = clf.score(vec.transform(Xte), yte)
    gain = "" if previous is None else "%+.1f points" % (100 * (acc - previous))
    print("%-10s %-12.1f %s" % ("{:,}".format(n), 100 * acc, gain))
    previous = acc

print("\nThe curve flattens. Label a hundred, fit, and look at the shape before you decide")
print("whether the cheaper next step is more labels or a better model.")
print("\nIf it is still climbing steeply, buy labels. If it has flattened, more labels will")
print("not help and you need different features, a different model, or a different task.")
