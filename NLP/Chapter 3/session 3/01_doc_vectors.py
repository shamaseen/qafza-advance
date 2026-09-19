# USAGE
# python3 01_doc_vectors.py
#
# Four ways to turn a whole document into one vector, scored by the same classifier.

import os
import sys

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

texts, labels, tier = ND.movie_reviews(200)
print("corpus: %s, %d documents" % (tier, len(texts)))


def score(name, X):
    acc = float(np.mean(cross_val_score(LogisticRegression(max_iter=2000), X, labels, cv=5)))
    print("  %-34s %6s dimensions   %.1f%%" % (name, "{:,}".format(X.shape[1]), 100 * acc))
    return acc


print("\nfive-fold cross-validation:")
tfidf = TfidfVectorizer(min_df=2)
X_tfidf = tfidf.fit_transform(texts)
score("TF-IDF", X_tfidf)
score("TF-IDF then SVD to 100", TruncatedSVD(100, random_state=0).fit_transform(X_tfidf))

# ------------------- Mean of word vectors -------------------
vec_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "session 2", "vectors.npz")
if os.path.exists(vec_path):
    data = np.load(vec_path, allow_pickle=True)
    W, words = data["W"], list(data["words"])
    index = {w: i for i, w in enumerate(words)}
    import re

    mean = np.zeros((len(texts), W.shape[1]))
    for i, t in enumerate(texts):
        vecs = [W[index[w]] for w in re.findall(r"[a-z']+", t.lower()) if w in index]
        if vecs:
            mean[i] = np.mean(vecs, axis=0)
    score("mean of our own word vectors", mean)

    # weighted by idf, which usually helps a little
    idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
    weighted = np.zeros_like(mean)
    for i, t in enumerate(texts):
        num, den = np.zeros(W.shape[1]), 0.0
        for w in re.findall(r"[a-z']+", t.lower()):
            if w in index and w in idf:
                num += idf[w] * W[index[w]]
                den += idf[w]
        if den:
            weighted[i] = num / den
    score("the same, weighted by idf", weighted)
else:
    print("  (run ../session 2/03_word2vec_numpy.py to add the word-vector rows)")

print("\nAveraging throws the order away twice over: once inside the vector, and once across")
print("the document. It still works, because topic is mostly a bag of words - and it stops")
print("working the moment the task is about which word came first.")
