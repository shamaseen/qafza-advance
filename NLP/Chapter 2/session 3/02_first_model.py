# USAGE
# python3 02_first_model.py
# python3 02_first_model.py --min-df 5
#
# The whole classical pipeline in twelve lines, and what each line is doing.

import argparse
import os
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("--min-df", type=int, default=2, help="drop words seen in fewer than this many documents")
args = vars(ap.parse_args())

# ------------------- The twelve lines -------------------
texts, labels, tier = ND.movie_reviews(200)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=args["min_df"])
Xtr_v = vec.fit_transform(Xtr)
Xte_v = vec.transform(Xte)
clf = LogisticRegression(max_iter=1000)
clf.fit(Xtr_v, ytr)
acc = clf.score(Xte_v, yte)

print("corpus      :", tier)
print("train/test  : %d / %d documents" % (len(Xtr), len(Xte)))
print("features    : %s  (min_df=%d)" % ("{:,}".format(len(vec.vocabulary_)), args["min_df"]))
print("matrix      : %s, %.2f%% of it non-zero"
      % (Xtr_v.shape, 100 * Xtr_v.nnz / (Xtr_v.shape[0] * Xtr_v.shape[1])))
print("memory      : %.1f KB sparse, %.1f MB if it were dense"
      % (Xtr_v.data.nbytes / 1e3, Xtr_v.shape[0] * Xtr_v.shape[1] * 8 / 1e6))
print("accuracy    : %.1f%%" % (100 * acc))

# ------------------- fit_transform on train, transform on test -------------------
print("\nNote which call went where:")
print("  fit_transform(Xtr)  learns the vocabulary and the idf weights, from training only")
print("  transform(Xte)      uses them unchanged")
print("Fitting on the test set leaks it into the model, and the score you report is a lie.")

# ------------------- What the model learned -------------------
import numpy as np

names = vec.get_feature_names_out()
w = clf.coef_[0]
print("\ntowards positive:", ", ".join(names[i] for i in np.argsort(w)[-10:][::-1]))
print("towards negative:", ", ".join(names[i] for i in np.argsort(w)[:10]))
