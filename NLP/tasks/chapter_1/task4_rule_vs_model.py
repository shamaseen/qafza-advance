# USAGE
# python3 task4_rule_vs_model.py
#
# NLP chapter 1, task 4 - beat your own rule
# Fill in the TODOs. The worked answer is in solutions/task4_rule_vs_model.py.
#
# Write a keyword rule, score it, then train a model on the same split and see how much
# the model buys you.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, tier = ND.movie_reviews(200)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("corpus:", tier, "-", len(texts), "documents,", len(Xte), "held out")

# ------------------- 1. A rule -------------------
# TODO 1: fill these two sets with words you would expect in a positive or negative
#         review. Ten each is plenty.
POSITIVE = set()
NEGATIVE = set()


def rule(doc):
    """1 if the document looks positive, 0 if it looks negative."""
    # TODO 2: count how many positive and negative words appear, and return 1 or 0.
    return 0


# ------------------- 2. Score the rule -------------------
rule_acc = float(np.mean([rule(d) == y for d, y in zip(Xte, yte)]))
print("\nrule           %.1f%%" % (100 * rule_acc))

# ------------------- 3. A model on the same split -------------------
# TODO 3: fit a TfidfVectorizer on Xtr, train a LogisticRegression, and score it on Xte.
model_acc = 0.0
print("model          %.1f%%" % (100 * model_acc))

# ------------------- 4. The check -------------------
if not POSITIVE or not model_acc:
    print("\nfill in the TODOs above and these checks will run")
else:
    assert rule_acc > 0.5, "your rule is no better than guessing - add better words"
    assert tier.startswith("TINY") or model_acc > rule_acc + 0.10, \
        "the model should beat your rule by at least 10 points (rule %.1f%%, model %.1f%%)" \
        % (100 * rule_acc, 100 * model_acc)
    print("\nthe model beats the rule by %.0f points" % (100 * (model_acc - rule_acc)))

# TODO 5: print the ten words the model leans on most in each direction, and say in a
#         comment how many of them you would have thought of yourself.
