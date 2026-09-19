# USAGE
# python3 01_heuristic_baseline.py
#
# Ship a rule in week one. It sets the number every model after it has to beat, and it
# is the fallback when the model is unsure.

import os
import sys

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, tier = ND.movie_reviews(200)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("corpus:", tier, "-", len(Xte), "documents held out")

# ------------------- 0. The baseline below the baseline -------------------
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
print("\nalways answer the commonest label : %.1f%%" % (100 * dummy.score(Xte, yte)))

# ------------------- 1. A keyword rule -------------------
POS = {"great", "excellent", "wonderful", "best", "brilliant", "beautiful", "perfect", "love"}
NEG = {"bad", "worst", "boring", "awful", "stupid", "waste", "terrible", "dull"}


def rule(doc):
    low = doc.lower()
    return int(sum(low.count(w) for w in POS) >= sum(low.count(w) for w in NEG))


rule_acc = float(np.mean([rule(d) == y for d, y in zip(Xte, yte)]))
print("a keyword rule                    : %.1f%%" % (100 * rule_acc))

# ------------------- 2. Where the rule is confident -------------------
def margin(doc):
    low = doc.lower()
    return sum(low.count(w) for w in POS) - sum(low.count(w) for w in NEG)


margins = [abs(margin(d)) for d in Xte]
for threshold in (0, 1, 3, 5):
    covered = [(d, y) for d, y in zip(Xte, yte) if abs(margin(d)) > threshold]
    if not covered:
        continue
    acc = float(np.mean([rule(d) == y for d, y in covered]))
    print("  when |positive - negative| > %d : %.1f%% on %.0f%% of the documents"
          % (threshold, 100 * acc, 100 * len(covered) / len(Xte)))

print("\nThat last table is the useful one. A rule that is right 85%% of the time on half the")
print("documents is a system: it answers the easy half and escalates the rest.")
print("Chapter 4 does exactly this with a model's confidence instead of a word count.")
