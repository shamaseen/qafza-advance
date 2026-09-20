# USAGE
# python3 solutions/task2_beat_the_baseline.py
#
# NLP chapter 4, task 2 - the worked answer.

import os
import sys

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("%s, %d classes, %d train / %d test" % (tier, len(names), len(Xtr), len(Xte)))

# ------------------- 1. The baseline -------------------
baseline = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).score(Xte, yte)
print("\nbaseline: %.1f%%" % (100 * baseline))

# ------------------- 2. Your model -------------------
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
model_acc = clf.score(vec.transform(Xte), yte)
print("your model: %.1f%%" % (100 * model_acc))

# ------------------- 3. The check -------------------
if tier.startswith("TINY"):
    # the fallback corpus is 20 documents: too few to train anything, and the check
    # would be asserting a fact about the corpus rather than about your model
    print("\n%+.1f points against the baseline - but this is the %s corpus."
          % (100 * (model_acc - baseline), tier))
    print("Twenty documents cannot support this comparison. Fetch the real corpus")
    print("(python3 -m nltk.downloader movie_reviews, or let sklearn fetch 20 newsgroups)")
    print("and run it again; the check below only runs on a real corpus.")
else:
    assert model_acc > baseline + 0.30, \
        "you need to beat the baseline by 30 points; you have %+.1f" % (100 * (model_acc - baseline))
    print("\n%+.1f points over the baseline" % (100 * (model_acc - baseline)))

# ------------------- 4. Four settings, measured -------------------
print("\n%-10s %-14s %s" % ("min_df", "sublinear_tf", "accuracy"))
best = (None, 0)
for min_df in (1, 5):
    for sub in (False, True):
        v = TfidfVectorizer(min_df=min_df, sublinear_tf=sub)
        c = LogisticRegression(max_iter=2000).fit(v.fit_transform(Xtr), ytr)
        acc = c.score(v.transform(Xte), yte)
        print("%-10d %-14s %.1f%%   (%s features)" % (min_df, sub, 100 * acc,
                                                      "{:,}".format(len(v.vocabulary_))))
        if acc > best[1]:
            best = ((min_df, sub), acc)
print("\nbest: min_df=%d, sublinear_tf=%s at %.1f%%" % (best[0][0], best[0][1], 100 * best[1]))
# min_df=1 keeps every word that appears once - tens of thousands of features the model
# cannot learn anything from, and a slower fit. sublinear_tf takes the log of the count,
# which stops one long document's repeated word dominating its own vector. Neither
# setting is worth more than about a point here; the split and the baseline mattered more.
