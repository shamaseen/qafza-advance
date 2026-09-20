# USAGE
# python3 04_confusion_and_errors.py
# python3 04_confusion_and_errors.py --show 5
#
# One accuracy number hides which mistake you are making. Look at the matrix, then read
# the documents themselves.

import argparse
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-n", "--show", type=int, default=3, help="how many mistakes to print")
args = vars(ap.parse_args())

texts, labels, names, tier = ND.newsgroups(subset="train")
short = [n.split(".")[-1] for n in names]
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
Vte = vec.transform(Xte)
pred = clf.predict(Vte)
prob = clf.predict_proba(Vte)

# ------------------- The matrix -------------------
cm = confusion_matrix(yte, pred)
print("rows are the truth, columns are the prediction\n")
print("%-12s" % "" + "".join("%-12s" % s for s in short))
for i, row in enumerate(cm):
    print("%-12s" % short[i] + "".join("%-12d" % v for v in row))

off = cm - np.diag(np.diag(cm))
r, c = np.unravel_index(np.argmax(off), off.shape)
print("\nthe commonest mistake: %d documents that are really %s were called %s"
      % (off[r, c], short[r], short[c]))
print("\n" + classification_report(yte, pred, target_names=short))

# ------------------- Read the confident mistakes -------------------
wrong = [i for i in range(len(yte)) if pred[i] != yte[i]]
wrong.sort(key=lambda i: -prob[i].max())
print("the %d most confident mistakes:" % args["show"])
for i in wrong[:args["show"]]:
    print("\n" + "-" * 70)
    print("truth %s, predicted %s, confidence %.2f"
          % (short[yte[i]], short[pred[i]], prob[i].max()))
    print(" ".join(Xte[i].split())[:300])

print("\n" + "-" * 70)
print("Sort by confidence and read twenty. You will find labelling errors, documents no")
print("model could get, and patterns you can fix. Only the third kind is worth model work.")
