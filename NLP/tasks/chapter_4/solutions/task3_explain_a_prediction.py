# USAGE
# python3 solutions/task3_explain_a_prediction.py
#
# NLP chapter 4, task 3 - the worked answer.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
short = [n.split(".")[-1] for n in names]
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
rng = np.random.default_rng(0)


def explain(doc, top=5):
    """Return [(word, how much the confidence drops without it)], biggest first."""
    p0 = clf.predict_proba(vec.transform([doc]))[0]
    said = int(np.argmax(p0))
    out = []
    for w in [w for w in dict.fromkeys(doc.lower().split()) if w in vec.vocabulary_][:80]:
        without = " ".join(t for t in doc.split() if t.lower() != w)
        out.append((w, float(p0[said] - clf.predict_proba(vec.transform([without]))[0][said])))
    out.sort(key=lambda t: -t[1])
    return out[:top]


# ------------------- The check -------------------
top_drops, random_drops = [], []
for i in range(min(20, len(Xte))):
    doc = Xte[i]
    ranked = explain(doc)
    if not ranked:
        continue
    p0 = clf.predict_proba(vec.transform([doc]))[0]
    said = int(np.argmax(p0))
    best_word = ranked[0][0]
    known = [w for w in dict.fromkeys(doc.lower().split()) if w in vec.vocabulary_]
    if len(known) < 3:
        continue
    other = rng.choice([w for w in known if w != best_word])
    for word, bucket in ((best_word, top_drops), (other, random_drops)):
        without = " ".join(t for t in doc.split() if t.lower() != word)
        bucket.append(p0[said] - clf.predict_proba(vec.transform([without]))[0][said])

print("removing the top-ranked word   : mean drop %+.4f" % np.mean(top_drops))
print("removing a random known word   : mean drop %+.4f" % np.mean(random_drops))
assert np.mean(top_drops) > np.mean(random_drops), \
    "your explanation is no better than picking a word at random"
print("\nthe explanation is doing something real")

# ------------------- One it got wrong -------------------
pred = clf.predict(vec.transform(Xte))
wrong = [i for i in range(len(yte)) if pred[i] != yte[i]]
i = wrong[0]
print("\n" + "-" * 70)
print("predicted %s, truth %s" % (short[pred[i]], short[yte[i]]))
print(" ".join(Xte[i].split())[:260])
print("\nwhat held that answer up:")
for w, d in explain(Xte[i]):
    print("  %-16s %+.4f" % (w, d))
# What it tells you that accuracy does not: *which* evidence the model used. If the top
# words are content words from the wrong topic, the document is genuinely ambiguous. If
# they are an email domain, a signature, or a quoting artefact, the model has learned
# something about the corpus rather than about the task - and that will not survive
# contact with real data.
