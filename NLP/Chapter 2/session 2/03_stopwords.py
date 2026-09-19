# USAGE
# python3 03_stopwords.py
# python3 03_stopwords.py --keep-negations
#
# Removing stopwords is not free. Measure it before you decide, on your own task.

import argparse
import os
import sys

import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("--keep-negations", action="store_true", help="keep not/no/never/n't in the vocabulary")
args = vars(ap.parse_args())

STOP = set(stopwords.words("english"))
print("nltk's English stopword list: %d words" % len(STOP))
print("the first twenty:", sorted(STOP)[:20])
print("\nnote what is in there:", [w for w in ("not", "no", "nor", "never", "against") if w in STOP])

# ------------------- On one document -------------------
texts, labels, tier = ND.movie_reviews(200)
toks = [w for w in word_tokenize(texts[0].lower()) if w.isalpha()]
kept = [w for w in toks if w not in STOP]
print("\none review: %s tokens -> %s after removal (%.0f%% gone)"
      % ("{:,}".format(len(toks)), "{:,}".format(len(kept)), 100 * (1 - len(kept) / len(toks))))

# ------------------- On the task -------------------
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)


def score(stop):
    v = TfidfVectorizer(min_df=2, stop_words=list(stop) if stop else None)
    m = LogisticRegression(max_iter=1000).fit(v.fit_transform(Xtr), ytr)
    return float(m.score(v.transform(Xte), yte)), len(v.vocabulary_)


keep_all, n_all = score(None)
drop_all, n_dropped = score(STOP)
keep_neg, n_neg = score(STOP - {"not", "no", "nor", "never"})

print("\n%-34s %-10s %s" % ("vocabulary", "features", "accuracy"))
print("%-34s %-10s %.1f%%" % ("every word", "{:,}".format(n_all), 100 * keep_all))
print("%-34s %-10s %.1f%%" % ("stopwords removed", "{:,}".format(n_dropped), 100 * drop_all))
print("%-34s %-10s %.1f%%" % ("removed, but negations kept", "{:,}".format(n_neg), 100 * keep_neg))

print("\nRemoving them moved accuracy by %+.1f points on this task." % (100 * (drop_all - keep_all)))
print("'not' is in the list, and this is sentiment: 'not good' and 'good' become the same")
print("document. Keeping the negations scores %.1f%%." % (100 * keep_neg))
print("\nStopword removal helps when the task is about topic, and hurts when it is about stance.")
