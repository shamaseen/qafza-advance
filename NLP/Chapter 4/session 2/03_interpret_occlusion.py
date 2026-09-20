# USAGE
# python3 03_interpret_occlusion.py
# python3 03_interpret_occlusion.py --doc 5
#
# Why did it say that? Take one word out at a time and watch the probability move.
# No extra library, and it works on any model with predict_proba.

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
ap.add_argument("-d", "--doc", type=int, default=0, help="which test document to explain")
args = vars(ap.parse_args())

texts, labels, names, tier = ND.newsgroups(subset="train")
short = [n.split(".")[-1] for n in names]
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)

doc = Xte[args["doc"]]
probs = clf.predict_proba(vec.transform([doc]))[0]
said = int(np.argmax(probs))
print("document %d" % args["doc"])
print(" ".join(doc.split())[:400])
print("\npredicted %s (%.3f), truth %s" % (short[said], probs[said], short[yte[args["doc"]]]))

# ------------------- Occlusion -------------------
candidates = [w for w in dict.fromkeys(doc.lower().split()) if w in vec.vocabulary_][:80]
deltas = []
for w in candidates:
    without = " ".join(t for t in doc.split() if t.lower() != w)
    p = clf.predict_proba(vec.transform([without]))[0][said]
    deltas.append((w, probs[said] - p))
deltas.sort(key=lambda t: -abs(t[1]))

print("\nremoving one word changes the confidence by:")
for w, d in deltas[:12]:
    bar = "#" * int(abs(d) * 200)
    print("  %-18s %+.4f  %s" % (w, d, bar))

print("\nPositive means the word was holding the answer up; negative means it was arguing")
print("against it. This is occlusion: n+1 predictions and no new dependency.")
print("\nIt has a real limit: remove one word at a time and you never see a pair of words")
print("that only matter together. That is what SHAP and LIME try to approximate.")
