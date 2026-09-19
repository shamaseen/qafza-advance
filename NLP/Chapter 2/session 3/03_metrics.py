# USAGE
# python3 03_metrics.py
#
# Precision, recall and F1 worked out from the confusion matrix by hand, then checked
# against scikit-learn. If the two disagree, this script fails loudly.

import os
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             classification_report)
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, tier = ND.movie_reviews(200)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2)
clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(Xtr), ytr)
pred = clf.predict(vec.transform(Xte))

# ------------------- The four numbers -------------------
tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
print("                 predicted negative   predicted positive")
print("really negative  %-20d %d" % (tn, fp))
print("really positive  %-20d %d" % (fn, tp))

# ------------------- By hand -------------------
accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print("\naccuracy  = (%d + %d) / %d          = %.4f" % (tp, tn, len(yte), accuracy))
print("precision = %d / (%d + %d)            = %.4f   of what we called positive, how much was" % (tp, tp, fp, precision))
print("recall    = %d / (%d + %d)            = %.4f   of what was positive, how much we caught" % (tp, tp, fn, recall))
print("F1        = 2PR / (P + R)           = %.4f   the harmonic mean, so one bad number sinks it" % f1)

# ------------------- Against sklearn -------------------
p, r, f, _ = precision_recall_fscore_support(yte, pred, average="binary")
assert abs(p - precision) < 1e-12 and abs(r - recall) < 1e-12 and abs(f - f1) < 1e-12, \
    "the hand arithmetic and sklearn disagree"
print("\nsklearn agrees to twelve decimal places")
print("\n" + classification_report(yte, pred, target_names=["negative", "positive"]))

# ------------------- Which mistake costs more -------------------
print("Precision and recall move in opposite directions as you change the threshold.")
print("Which one you optimise is a business question, not a modelling one: a spam filter")
print("that deletes an invoice is worse than one that lets ten adverts through.")
