# USAGE
# python3 solutions/task4_rule_vs_model.py
#
# NLP chapter 1, task 4 - the worked answer.

import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

texts, labels, tier = ND.movie_reviews(200)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("corpus:", tier, "-", len(texts), "documents,", len(Xte), "held out")

# ------------------- 1. A rule -------------------
POSITIVE = {"great", "excellent", "wonderful", "best", "brilliant", "beautiful",
            "perfect", "love", "enjoyable", "superb"}
NEGATIVE = {"bad", "worst", "boring", "awful", "stupid", "waste", "terrible",
            "dull", "poor", "mess"}


def rule(doc):
    """1 if the document looks positive, 0 if it looks negative."""
    low = doc.lower()
    return int(sum(low.count(w) for w in POSITIVE) >= sum(low.count(w) for w in NEGATIVE))


# ------------------- 2. Score the rule -------------------
rule_acc = float(np.mean([rule(d) == y for d, y in zip(Xte, yte)]))
print("\nrule           %.1f%%   (%d + %d words, written by hand)"
      % (100 * rule_acc, len(POSITIVE), len(NEGATIVE)))

# ------------------- 3. A model on the same split -------------------
tfidf = TfidfVectorizer(min_df=2)
clf = LogisticRegression(max_iter=1000).fit(tfidf.fit_transform(Xtr), ytr)
model_acc = float(clf.score(tfidf.transform(Xte), yte))
print("model          %.1f%%   (%s features, learned from %d documents)"
      % (100 * model_acc, "{:,}".format(len(tfidf.vocabulary_)), len(Xtr)))

# ------------------- 4. The check -------------------
assert rule_acc > 0.5, "your rule is no better than guessing - add better words"
if tier.startswith("TINY"):
    # the fallback corpus is 20 sentences: a hand-written rule can beat a model on that,
    # and the check would be measuring the corpus rather than your work
    print("\n%s: %+.0f points. Too few documents for this comparison to mean anything -"
          % (tier, 100 * (model_acc - rule_acc)))
    print("fetch the real corpus (python3 -m nltk.downloader movie_reviews) and run it again.")
else:
    assert model_acc > rule_acc + 0.10, \
        "the model should beat your rule by at least 10 points (rule %.1f%%, model %.1f%%)" \
        % (100 * rule_acc, 100 * model_acc)
    print("\nthe model beats the rule by %.0f points" % (100 * (model_acc - rule_acc)))

# ------------------- 5. What the model leans on -------------------
names = tfidf.get_feature_names_out()
w = clf.coef_[0]
print("\ntowards positive:", ", ".join(names[i] for i in np.argsort(w)[-10:][::-1]))
print("towards negative:", ", ".join(names[i] for i in np.argsort(w)[:10]))
overlap = {names[i] for i in np.argsort(w)[-10:]} & POSITIVE
print("\nof the ten it leans on, %d were in your list" % len(overlap))
# On this split: none of them. The words it leans on hardest are function words and
# film titles - 'and', 'the', 'seagal', 'spawn' - which is a real result, not a bug.
# With no stopword removal the model will happily use any word that correlates with
# the label in this sample, including ones that cannot generalise. Chapter 2 removes
# them and measures what that costs; chapter 4 asks whether the model was right to
# use them in the first place.
