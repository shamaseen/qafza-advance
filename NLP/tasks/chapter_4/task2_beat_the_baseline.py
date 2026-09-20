# USAGE
# python3 task2_beat_the_baseline.py
#
# NLP chapter 4, task 2 - beat the number that means nothing
# Fill in the TODOs. The worked answer is in solutions/task2_beat_the_baseline.py.

import os
import sys

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("%s, %d classes, %d train / %d test" % (tier, len(names), len(Xtr), len(Xte)))

# ------------------- 1. The baseline -------------------
baseline = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).score(Xte, yte)
print("\nbaseline: %.1f%%" % (100 * baseline))

# ------------------- 2. Your model -------------------
# TODO 1: vectorise with TfidfVectorizer (fit on Xtr only) and fit any classifier you
#         like. Score it on the test set.
model_acc = 0.0
print("your model: %.1f%%" % (100 * model_acc))

# ------------------- 3. The check -------------------
if not model_acc:
    print("\nfill in TODO 1 above and this check will run")
else:
    assert tier.startswith("TINY") or model_acc > baseline + 0.30, \
        "you need to beat the baseline by 30 points; you have %+.1f" % (100 * (model_acc - baseline))
    print("\n%+.1f points over the baseline" % (100 * (model_acc - baseline)))

# TODO 2: try min_df=1 against min_df=5, and sublinear_tf on and off. Print all four
#         scores and keep the best.
