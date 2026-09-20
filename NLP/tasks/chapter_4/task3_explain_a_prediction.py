# USAGE
# python3 task3_explain_a_prediction.py
#
# NLP chapter 4, task 3 - explain one prediction, and check the explanation is real
# Fill in the TODOs. The worked answer is in solutions/task3_explain_a_prediction.py.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
rng = np.random.default_rng(0)


def explain(doc, top=5):
    """Return [(word, how much the confidence drops without it)], biggest first."""
    # TODO 1: predict the document, then for each word in it that the vectoriser knows,
    #         predict again with that word removed and record the change in confidence
    #         for the originally predicted class.
    return []


# ------------------- The check -------------------
# Over 20 documents, removing the word your explanation ranks first should hurt the
# model's confidence more than removing a word at random.
top_drops, random_drops = [], []
for i in range(min(20, len(Xte))):
    doc = Xte[i]
    ranked = explain(doc)
    if not ranked:
        break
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

if not top_drops:
    print("fill in TODO 1 above and this check will run")
else:
    print("removing the top-ranked word   : mean drop %+.4f" % np.mean(top_drops))
    print("removing a random known word   : mean drop %+.4f" % np.mean(random_drops))
    assert np.mean(top_drops) > np.mean(random_drops), \
        "your explanation is no better than picking a word at random"
    print("\nthe explanation is doing something real")

# TODO 2: print the explanation for one document you got wrong, and say in a comment
#         what it tells you that the accuracy number does not.
