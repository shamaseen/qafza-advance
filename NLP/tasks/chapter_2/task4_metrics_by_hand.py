# USAGE
# python3 task4_metrics_by_hand.py
#
# NLP chapter 2, task 4 - the four numbers, and the baseline
# Fill in the TODOs. The worked answer is in solutions/task4_metrics_by_hand.py.

import os
import sys

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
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
# TODO 1: work out precision, recall and F1 from tn, fp, fn and tp. No sklearn.
#         Mind the zeros: every one of the three denominators can be zero, and sklearn
#         defines all of those cases as 0.0 rather than raising or returning nan. If your
#         F1 comes out nan, that is the case you have not handled.
precision = 0.0
recall = 0.0
f1 = 0.0
print("\nprecision %.4f   recall %.4f   F1 %.4f" % (precision, recall, f1))

# ------------------- 3. The check -------------------
p, r, f, _ = precision_recall_fscore_support(yte, pred, average="binary")
if not precision:
    print("\nfill in TODO 1 above and this check will run")
    print("sklearn says: precision %.4f, recall %.4f, F1 %.4f" % (p, r, f))
else:
    assert abs(precision - p) < 1e-12, "precision is off: %.6f vs %.6f" % (precision, p)
    assert abs(recall - r) < 1e-12, "recall is off: %.6f vs %.6f" % (recall, r)
    assert abs(f1 - f) < 1e-12, "F1 is off: %.6f vs %.6f" % (f1, f)
    print("all three match sklearn to twelve decimal places")

# ------------------- 4. The baseline -------------------
# TODO 2: fit a DummyClassifier(strategy="most_frequent"), predict, and print its
#         accuracy and its F1. The F1 should be exactly 0.0 - say why in a comment.
