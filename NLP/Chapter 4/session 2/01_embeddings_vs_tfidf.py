# USAGE
# python3 01_embeddings_vs_tfidf.py
#
# Three representations, one classifier, one split. The winner is usually not the one
# people expect.

import os
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("%s, %d classes, %d train / %d test\n" % (tier, len(names), len(Xtr), len(Xte)))

results = []


def score(name, vec):
    t0 = time.perf_counter()
    A = vec.fit_transform(Xtr)
    m = LogisticRegression(max_iter=2000).fit(A, ytr)
    acc = m.score(vec.transform(Xte), yte)
    results.append((name, acc, time.perf_counter() - t0, A.shape[1]))
    print("%-30s %6.1f%%   %5.1f s   %s features" % (name, 100 * acc, results[-1][2],
                                                     "{:,}".format(A.shape[1])))


score("word TF-IDF", TfidfVectorizer(min_df=2, sublinear_tf=True))
score("character 3-5 grams", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                             sublinear_tf=True))

# ------------------- A pretrained encoder, frozen -------------------
try:
    import torch
    from transformers import AutoTokenizer, AutoModel

    tok = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
    enc = AutoModel.from_pretrained("prajjwal1/bert-tiny").eval()

    def features(docs):
        out = []
        with torch.no_grad():
            for i in range(0, len(docs), 32):
                b = tok(docs[i:i + 32], truncation=True, max_length=128, padding=True,
                        return_tensors="pt")
                out += enc(**b).last_hidden_state[:, 0].tolist()
        return np.array(out)

    t0 = time.perf_counter()
    m = LogisticRegression(max_iter=3000).fit(features(Xtr), ytr)
    acc = m.score(features(Xte), yte)
    print("%-30s %6.1f%%   %5.1f s   128 features" % ("bert-tiny [CLS], frozen", 100 * acc,
                                                      time.perf_counter() - t0))
    print("\nThe frozen network loses. Its weights were never told about these four newsgroups,")
    print("so you are asking a general-purpose encoder a question it was not trained for.")
    print("The next script unfreezes it.")
except Exception as exc:
    print("\n(skipping the transformer row: %s)" % type(exc).__name__)
