# USAGE
# python3 solutions/task4_metrics_by_hand.py
#
# NLP chapter 2, task 4 - the worked answer.

import os
import sys

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, f1_score,
                             accuracy_score)
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

texts, labels, tier = ND.movie_reviews(200)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2)
clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(Xtr), ytr)
pred = clf.predict(vec.transform(Xte))

# ------------------- 1. The confusion matrix -------------------
tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
print("true negative %d   false positive %d" % (tn, fp))
print("false negative %d   true positive %d" % (fn, tp))

# ------------------- 2. By hand -------------------
# Each denominator can be zero - on a tiny corpus a class can go unpredicted entirely -
# and sklearn defines every one of those cases as 0.0 rather than raising.
precision = tp / (tp + fp) if (tp + fp) else 0.0
recall = tp / (tp + fn) if (tp + fn) else 0.0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
print("\nprecision %.4f   recall %.4f   F1 %.4f" % (precision, recall, f1))

# ------------------- 3. The check -------------------
p, r, f, _ = precision_recall_fscore_support(yte, pred, average="binary")
assert abs(precision - p) < 1e-12, "precision is off: %.6f vs %.6f" % (precision, p)
assert abs(recall - r) < 1e-12, "recall is off: %.6f vs %.6f" % (recall, r)
assert abs(f1 - f) < 1e-12, "F1 is off: %.6f vs %.6f" % (f1, f)
print("all three match sklearn to twelve decimal places")

# ------------------- 4. The baseline -------------------
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
d_pred = dummy.predict(Xte)
d_acc = accuracy_score(yte, d_pred)
d_f1 = f1_score(yte, d_pred, zero_division=0)
print("\nthe do-nothing baseline: accuracy %.3f, F1 %.3f" % (d_acc, d_f1))
assert d_f1 == 0.0, "the majority baseline should have an F1 of exactly zero"
# Why exactly zero: it never predicts the positive class, so tp = 0. Precision and
# recall are both 0, and so is their harmonic mean. Accuracy, meanwhile, is whatever
# share the majority class happens to have - here %.0f%%. That is the whole argument
# for reporting F1 and the baseline together.
print("your model's F1 is %.3f against the baseline's %.3f" % (f1, d_f1))
