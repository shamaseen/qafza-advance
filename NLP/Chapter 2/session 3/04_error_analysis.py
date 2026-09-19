# USAGE
# python3 04_error_analysis.py
# python3 04_error_analysis.py --show 5
#
# Read the documents your model got wrong. It is the highest-value hour in any NLP
# project, and no metric will tell you what this tells you.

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
ap.add_argument("-n", "--show", type=int, default=3, help="how many mistakes to print")
args = vars(ap.parse_args())

texts, labels, tier = ND.movie_reviews(200)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2)
clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(Xtr), ytr)
Xte_v = vec.transform(Xte)
pred = clf.predict(Xte_v)
prob = clf.predict_proba(Xte_v)[:, 1]

wrong = [i for i in range(len(yte)) if pred[i] != yte[i]]
print("%d mistakes out of %d (%.1f%% accuracy)"
      % (len(wrong), len(yte), 100 * (1 - len(wrong) / len(yte))))

# ------------------- The confident mistakes hurt most -------------------
wrong.sort(key=lambda i: -abs(prob[i] - 0.5))
names = vec.get_feature_names_out()
w = clf.coef_[0]

for i in wrong[:args["show"]]:
    print("\n" + "=" * 70)
    print("truth %s, predicted %s, confidence %.2f"
          % (("positive" if yte[i] else "negative"), ("positive" if pred[i] else "negative"),
             max(prob[i], 1 - prob[i])))
    print(Xte[i][:400].strip().replace("\n", " "))
    row = Xte_v[i].toarray()[0]
    pushed = np.argsort(row * w)
    direction = "positive" if pred[i] else "negative"
    top = pushed[-5:][::-1] if pred[i] else pushed[:5]
    print("\nwords that pushed it %s: %s" % (direction, ", ".join(names[j] for j in top)))

# ------------------- What to do with what you find -------------------
print("\n" + "=" * 70)
print("Sort your mistakes by confidence and read the top twenty. You will usually find")
print("three kinds: labels that are wrong, documents no model could get, and a pattern")
print("you can fix with a feature. Only the third kind is worth model work.")
