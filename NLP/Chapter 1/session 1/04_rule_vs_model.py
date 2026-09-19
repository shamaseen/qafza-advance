# USAGE
# python3 04_rule_vs_model.py
# python3 04_rule_vs_model.py --docs 400
#
# The same sentiment task three ways: a keyword rule anyone can read, TF-IDF with
# logistic regression, and a pretrained network used as a frozen feature extractor.
# The order they come in is the point of chapter 1.

import argparse
import os
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-n", "--docs", type=int, default=400, help="how many reviews to use in total")
ap.add_argument("--no-bert", action="store_true", help="skip the pretrained model")
args = vars(ap.parse_args())

texts, labels, tier = ND.movie_reviews(args["docs"] // 2)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("corpus: %s, %d documents, %d held out for the test" % (tier, len(texts), len(Xte)))

# ------------------- 1. A rule you can read -------------------
POS = {"great", "excellent", "wonderful", "best", "brilliant", "beautiful", "perfect", "love", "enjoyable"}
NEG = {"bad", "worst", "boring", "awful", "stupid", "waste", "terrible", "dull", "poor"}


def rule(doc):
    low = doc.lower()
    return int(sum(low.count(w) for w in POS) >= sum(low.count(w) for w in NEG))


t0 = time.perf_counter()
rule_acc = float(np.mean([rule(d) == y for d, y in zip(Xte, yte)]))
print("\n1  keyword rule       %.1f%%   %.3f s   (%d positive words, %d negative)"
      % (100 * rule_acc, time.perf_counter() - t0, len(POS), len(NEG)))

# ------------------- 2. Machine learning -------------------
t0 = time.perf_counter()
tfidf = TfidfVectorizer(min_df=2)
Xtr_v = tfidf.fit_transform(Xtr)
lr = LogisticRegression(max_iter=1000).fit(Xtr_v, ytr)
ml_acc = float(lr.score(tfidf.transform(Xte), yte))
print("2  TF-IDF + logreg    %.1f%%   %.3f s   (%s features)"
      % (100 * ml_acc, time.perf_counter() - t0, "{:,}".format(len(tfidf.vocabulary_))))

# what it learned, which you can read
weights = lr.coef_[0]
names = tfidf.get_feature_names_out()
top_pos = [names[i] for i in np.argsort(weights)[-8:][::-1]]
top_neg = [names[i] for i in np.argsort(weights)[:8]]
print("     words it leans positive on:", ", ".join(top_pos))
print("     words it leans negative on:", ", ".join(top_neg))

# ------------------- 3. A pretrained network, frozen -------------------
if not args["no_bert"]:
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel

        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
        mdl = AutoModel.from_pretrained("prajjwal1/bert-tiny").eval()

        def features(docs):
            out = []
            with torch.no_grad():
                for i in range(0, len(docs), 32):
                    batch = tok(docs[i:i + 32], truncation=True, max_length=128,
                                padding=True, return_tensors="pt")
                    out += mdl(**batch).last_hidden_state[:, 0].tolist()
            return np.array(out)

        clf = LogisticRegression(max_iter=2000).fit(features(Xtr), ytr)
        dl_acc = float(clf.score(features(Xte), yte))
        print("3  bert-tiny, frozen  %.1f%%   %.1f s   (128 numbers per document)"
              % (100 * dl_acc, time.perf_counter() - t0))
        print("\nThe pretrained model comes last. Its weights never moved: this is what it")
        print("already thought, about reviews it was never trained on. Fine-tuning is what")
        print("makes it win, and that is chapter 6.")
    except Exception as exc:
        print("3  bert-tiny          skipped (%s)" % type(exc).__name__)

print("\nThe rule costs nothing and stops improving. The model costs labels and an hour,")
print("and beats it by %d points on the same words." % round(100 * (ml_acc - rule_acc)))
