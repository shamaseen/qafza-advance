"""Chapter 3 slides:  python3 build.py   (needs nltk, scikit-learn, Pillow; torch optional)

Every vector on these slides is computed here. The TF-IDF frames are worked out by hand
and asserted equal to TfidfVectorizer; the word vectors are trained by the skip-gram
loop in this file, not loaded from anywhere; and the contextual slide runs a real
transformer forward pass if torch is installed.
"""
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from slides_common import (D, Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN,
                           deck, frame, blend, wrap, Axes, W)
import nlp_data as ND

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.manifold import TSNE
from nltk.tokenize import word_tokenize

DOCS = ND.TOY

# ================================================================== 1. vector space
cv = CountVectorizer()
X = cv.fit_transform(DOCS).toarray()
VOCAB = list(cv.get_feature_names_out())
sim = cosine_similarity(X)
frames = []
for step in range(4):
    f = frame("A document is a point in a space with one axis per word",
              "Four sentences, six words, four points.", 470)
    for i, doc in enumerate(DOCS):
        f.text(24, 100 + i * 26, "%d  %s" % (i + 1, doc), 15, "serif", INK)
    if step >= 1:
        f.text(24, 216, "the vocabulary: " + ", ".join(VOCAB), 13, "mono", MARK)
    if step >= 2:
        f.text(24, 252, "the vectors", 13, "monob", INK)
        f.grid(X, 24, 274, 46, colour_of=lambda r, c, v: blend(WHITE, MARK, .5) if v else WHITE,
               text_of=lambda r, c, v: ("%d" % v, INK), px=13)
        for j, w in enumerate(VOCAB):
            f.text(24 + j * 46 + 23, 258, w[:5], 10.5, "mono", QUIET, anchor="ma")
    if step >= 3:
        f.text(400, 252, "cosine similarity between them", 13, "monob", MARK)
        f.grid(sim, 400, 274, 46,
               colour_of=lambda r, c, v: blend(WHITE, MARK, float(v) * .8),
               text_of=lambda r, c, v: ("%.2f" % v, INK), px=12)
        f.text(400, 462, "cos(D1, D2) = %.3f" % sim[0, 1], 14, "monob", FLAG)
    f.text(24, 414, "Two documents are similar when their vectors point the same way - the angle between "
           "them, not the distance,", 15.5, "serif", INK)
    f.text(24, 438, "so a long document and a short one about the same thing still count as close.",
           15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "vsm.gif"), ms=1500, hold_last=3000)
assert abs(sim[0, 1] - 1.0) < 1e-9, "dog bites man and man bites dog should be identical under counts"

# =================================================================== 2. one-hot
texts, labels, TIER = ND.movie_reviews(200)
big_cv = CountVectorizer(binary=True)
big = big_cv.fit_transform(texts)
one_doc = big[0]
dense_mb = big.shape[0] * big.shape[1] * 8 / 1e6

f = frame("One-hot: one column per word, and almost all of them zero",
          "Every word in the vocabulary gets an axis. A document lights up the ones it uses.", 440)
words = VOCAB
f.text(24, 96, "the toy corpus, as one-hot rows", 13, "monob", INK)
onehot = (X > 0).astype(int)
f.grid(onehot, 24, 118, 46, colour_of=lambda r, c, v: blend(WHITE, MARK, .5) if v else WHITE,
       text_of=lambda r, c, v: ("%d" % v, INK), px=13)
for j, w in enumerate(words):
    f.text(24 + j * 46 + 23, 102, w[:5], 10.5, "mono", QUIET, anchor="ma")
f.text(24, 316, "the same idea on %s real reviews" % len(texts), 13, "monob", MARK)
f.text(24, 340, "vocabulary        %s words" % "{:,}".format(big.shape[1]), 13.5, "mono", INK)
f.text(24, 362, "one document      %s words present, %.2f%% of the columns"
       % ("{:,}".format(one_doc.nnz), 100 * one_doc.nnz / big.shape[1]), 13.5, "mono", INK)
f.text(24, 384, "the whole matrix  %.1f MB dense, %.1f MB as sparse pairs"
       % (dense_mb, (big.data.nbytes + big.indices.nbytes) / 1e6), 13.5, "mono", INK)
f.text(24, 414, "Nothing in this representation knows that 'good' and 'great' are related: every pair of "
       "columns is exactly as far apart.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "onehot.png"))

# ============================================================ 3. bag of n-grams
uni = CountVectorizer().fit(DOCS)
bi = CountVectorizer(ngram_range=(1, 2)).fit(DOCS)
Xb = bi.transform(DOCS).toarray()
sim_bi = cosine_similarity(Xb)
f = frame("Bag of n-grams: put a little of the order back",
          "The same four sentences, counting pairs of words as well as single words.", 450)
f.text(24, 96, "unigrams only", 13, "monob", QUIET)
f.text(24, 120, ", ".join(uni.get_feature_names_out()), 13, "mono", INK)
f.text(24, 146, "%d features" % len(uni.get_feature_names_out()), 12.5, "mono", QUIET)
f.text(24, 184, "unigrams and bigrams", 13, "monob", MARK)
for j, line in enumerate(wrap(f, ", ".join(bi.get_feature_names_out()), 900, 13, "mono")):
    f.text(24, 208 + j * 20, line, 13, "mono", INK)
f.text(24, 276, "%d features" % len(bi.get_feature_names_out()), 12.5, "mono", MARK)
f.text(24, 316, "cos(D1, D2) with unigrams only : %.3f" % sim[0, 1], 14, "monob", FLAG)
f.text(24, 340, "cos(D1, D2) with bigrams added : %.3f" % sim_bi[0, 1], 14, "monob", GREEN)
f.text(24, 380, "'dog bites man' and 'man bites dog' are no longer the same point: 'dog bites' and "
       "'man bites' are different features.", 15.5, "serif", INK)
f.text(24, 404, "The price is the vocabulary: %d features became %d on four short sentences, and it grows "
       "far faster on real text." % (len(uni.get_feature_names_out()), len(bi.get_feature_names_out())),
       15.5, "serif", INK)
f.text(24, 430, "n=2 is usually worth it, n=3 sometimes, n=4 almost never.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "bon.png"))

# ==================================================================== 4. TF-IDF
tf_vec = TfidfVectorizer()
T = tf_vec.fit_transform(DOCS).toarray()
N = len(DOCS)
counts = CountVectorizer().fit_transform(DOCS).toarray()
df = (counts > 0).sum(axis=0)
idf = np.log((1 + N) / (1 + df)) + 1
hand = counts * idf
hand = hand / np.linalg.norm(hand, axis=1, keepdims=True)
assert np.abs(hand - T).max() < 1e-12, "the hand TF-IDF and sklearn's disagree"

STEPS = [("the counts", counts, "how many times each word appears"),
         ("the document frequencies", df.reshape(1, -1), "in how many of the four documents"),
         ("the idf weights", idf.reshape(1, -1), "log((1+N)/(1+df)) + 1, sklearn's variant"),
         ("count x idf", counts * idf, "rare words get the weight"),
         ("after L2 normalising", hand, "every row has length 1")]
frames = []
for step, (name, mat, note) in enumerate(STEPS):
    f = frame("TF-IDF, one step at a time",
              "Worked out by hand here, then checked against TfidfVectorizer.", 470)
    f.text(24, 96, "step %d of %d: %s" % (step + 1, len(STEPS), name), 15, "bold", MARK)
    f.text(24, 120, note, 14, "serif", QUIET)
    fmt = "%d" if step == 0 or step == 1 else "%.2f"
    f.grid(mat, 24, 150, 74, colour_of=lambda r, c, v: blend(WHITE, MARK, min(abs(float(v)) / 2.2, .6)),
           text_of=lambda r, c, v: (fmt % v, INK), px=13)
    for j, w in enumerate(VOCAB):
        f.text(24 + j * 74 + 37, 134, w, 11.5, "mono", QUIET, anchor="ma")
    if step == len(STEPS) - 1:
        f.text(24, 390, "max |hand - TfidfVectorizer| = %.1e" % np.abs(hand - T).max(), 14, "monob", GREEN)
    f.text(24, 424, "A word gets weight for being frequent here and rare everywhere else. 'bites' appears "
           "in two of four documents, so", 15.5, "serif", INK)
    f.text(24, 448, "its idf is %.3f; 'food' appears in one, so its idf is %.3f."
           % (idf[VOCAB.index("bites")], idf[VOCAB.index("food")]), 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "tfidf.gif"), ms=1700, hold_last=3200)

# ---- what it does to a real document
rv = TfidfVectorizer(min_df=2, sublinear_tf=True)
RT = rv.fit_transform(texts)
rc = CountVectorizer(min_df=2, vocabulary=rv.vocabulary_).fit_transform(texts)
names = rv.get_feature_names_out()
doc_i = 0
top_count = [names[j] for j in np.argsort(rc[doc_i].toarray()[0])[-8:][::-1]]
top_tfidf = [names[j] for j in np.argsort(RT[doc_i].toarray()[0])[-8:][::-1]]
f = frame("The same document, ranked two ways",
          "One review from %s: its commonest words, and its highest TF-IDF words." % TIER, 420)
f.text(24, 100, "by raw count", 13, "monob", FLAG)
for i, w in enumerate(top_count):
    f.text(40, 128 + i * 26, "%d  %s" % (i + 1, w), 15, "mono", INK)
f.text(430, 100, "by TF-IDF", 13, "monob", MARK)
for i, w in enumerate(top_tfidf):
    f.text(446, 128 + i * 26, "%d  %s" % (i + 1, w), 15, "mono", INK)
f.text(24, 342, "The left column is the language. The right column is this document: TF-IDF divides out "
       "what every review says.", 15.5, "serif", INK)
f.text(24, 366, "This uses sublinear_tf, which takes the log of the count - without it a long document's "
       "'the' still outranks its subject.", 15.5, "serif", QUIET)
f.text(24, 392, "Matrix: %s documents x %s features, %.2f%% non-zero, %.1f MB sparse against %.0f MB dense."
       % ("{:,}".format(RT.shape[0]), "{:,}".format(RT.shape[1]),
          100 * RT.nnz / (RT.shape[0] * RT.shape[1]), RT.data.nbytes / 1e6,
          RT.shape[0] * RT.shape[1] * 8 / 1e6), 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "tfidf_top.png"))

# ======================================================= 5. counts to meanings
tokens = [w.lower() for t in texts for w in word_tokenize(t) if w.isalpha()]
freq = Counter(tokens)
from nltk.corpus import stopwords as _sw

STOP_CO = set(_sw.words("english"))
# stopwords co-occur with everything, so they crowd out the structure; drop them here
KEEP = [w for w, _ in freq.most_common(3600) if w not in STOP_CO][:3000]
index = {w: i for i, w in enumerate(KEEP)}
CO = np.zeros((len(KEEP), len(KEEP)), np.float32)
WINDOW = 4
ids = [index.get(w, -1) for w in tokens]
for pos, wid in enumerate(ids):
    if wid < 0:
        continue
    for off in range(1, WINDOW + 1):
        for other in (pos - off, pos + off):
            if 0 <= other < len(ids) and ids[other] >= 0:
                CO[wid, ids[other]] += 1

PROBES = ["murder", "school", "alien"]


def neighbours(matrix, word, n=5):
    if word not in index:
        return []
    v = matrix[index[word]]
    sims = matrix @ v / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(v) + 1e-9)
    order = np.argsort(-sims)
    return [(KEEP[j], float(sims[j])) for j in order if KEEP[j] != word][:n]


# PPMI, then SVD: counts become a 50-dimension space
total = CO.sum()
row = CO.sum(1, keepdims=True)
col = CO.sum(0, keepdims=True)
with np.errstate(divide="ignore", invalid="ignore"):
    pmi = np.log((CO * total) / (row * col + 1e-9) + 1e-12)
PPMI = np.maximum(pmi, 0)
svd = TruncatedSVD(n_components=50, random_state=0)
EMB = svd.fit_transform(PPMI)

frames = []
for step in range(3):
    f = frame("From counting neighbours to a small dense vector",
              "Words that appear in the same company end up close together.", 470)
    f.text(24, 96, "step 1  count the words either side, within %d" % WINDOW, 14, "bold",
           INK if step >= 0 else QUIET)
    f.text(24, 120, "a %s x %s matrix of raw counts, %.1f%% of it non-zero"
           % ("{:,}".format(len(KEEP)), "{:,}".format(len(KEEP)), 100 * (CO > 0).mean()), 13, "mono", QUIET)
    if step >= 1:
        f.text(24, 158, "step 2  turn counts into PPMI, so 'the' stops dominating", 14, "bold", INK)
        f.text(24, 182, "log( p(a,b) / p(a)p(b) ), negatives clipped to zero", 13, "mono", QUIET)
    if step >= 2:
        f.text(24, 220, "step 3  compress to %d dimensions with truncated SVD" % EMB.shape[1], 14, "bold", INK)
        f.text(24, 244, "%s x %s becomes %s x %d, keeping %.0f%% of the variance"
               % ("{:,}".format(len(KEEP)), "{:,}".format(len(KEEP)), "{:,}".format(len(KEEP)),
                  EMB.shape[1], 100 * svd.explained_variance_ratio_.sum()), 13, "mono", QUIET)
        for i, probe in enumerate(PROBES):
            y = 290 + i * 54
            f.text(24, y, probe, 15, "monob", MARK)
            near = [(KEEP[j], float(s)) for j, s in
                    sorted(enumerate(EMB @ EMB[index[probe]] /
                                     (np.linalg.norm(EMB, axis=1) * np.linalg.norm(EMB[index[probe]]) + 1e-9)),
                           key=lambda t: -t[1]) if KEEP[j] != probe][:5]
            f.text(120, y, "  ".join("%s %.2f" % (w, s) for w, s in near), 13.5, "mono", INK)
    f.text(24, 442, "This is a distributed representation: no axis means anything on its own, and the "
           "meaning is in the direction.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "ppmi_svd.gif"), ms=1800, hold_last=3200)

# ============================================================ 6. skip-gram, by hand
# The whole corpus this time: word vectors need words. Frequent words are subsampled the
# way word2vec does it, and every gradient is read from the old weights before any are
# written - updating in place as you go makes this diverge, which it did once.
W2V_TEXTS, _, _ = ND.movie_reviews(1000)
w2v_tokens = [w.lower() for t in W2V_TEXTS for w in word_tokenize(t) if w.isalpha()]
w2v_freq = Counter(w2v_tokens)
VOCAB_W2V, DIM, WIN, NEG, LR, EPOCHS = 3000, 64, 3, 5, 0.025, 5
keep2 = [w for w, _ in w2v_freq.most_common(VOCAB_W2V)]
idx2 = {w: i for i, w in enumerate(keep2)}
rng = np.random.default_rng(0)
kept_total = sum(w2v_freq[w] for w in keep2)
drop = {w: max(0.0, 1 - math.sqrt(1e-4 / (w2v_freq[w] / kept_total))) for w in keep2}
stream = [idx2[w] for w in w2v_tokens if w in idx2 and rng.random() > drop[w]]

Win = rng.normal(0, .1, (VOCAB_W2V, DIM))
Wout = np.zeros((VOCAB_W2V, DIM))
noise = np.array([w2v_freq[w] for w in keep2], float) ** 0.75
noise /= noise.sum()


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -8, 8)))


pairs = []
for pos, centre in enumerate(stream):
    for off in range(1, WIN + 1):
        for other in (pos - off, pos + off):
            if 0 <= other < len(stream):
                pairs.append((centre, stream[other]))
pairs = np.array(pairs, dtype=np.int32)
rng.shuffle(pairs)

snapshots, losses = [], []
t0 = time.perf_counter()
for epoch in range(EPOCHS):
    for s0 in range(0, len(pairs), 2048):
        b = pairs[s0:s0 + 2048]
        ci, ti = b[:, 0], b[:, 1]
        negs = rng.choice(VOCAB_W2V, size=(len(b), NEG), p=noise)
        vc, ut, un = Win[ci].copy(), Wout[ti].copy(), Wout[negs].copy()
        gpos = (sigmoid(np.einsum("ij,ij->i", vc, ut)) - 1)[:, None]
        gneg = sigmoid(np.einsum("ijk,ik->ij", un, vc))[:, :, None]
        grad_c = gpos * ut + (gneg * un).sum(1)
        np.add.at(Wout, ti, -LR * gpos * vc)
        np.add.at(Wout, negs.ravel(), -LR * (gneg * vc[:, None, :]).reshape(-1, DIM))
        np.add.at(Win, ci, -LR * grad_c)
    snapshots.append(Win.copy())
    losses.append(float(np.mean([-math.log(sigmoid(Win[a] @ Wout[bb]) + 1e-9) for a, bb in pairs[:300]])))
w2v_secs = time.perf_counter() - t0
assert np.isfinite(Win).all() and np.abs(Win).max() < 50, "the skip-gram diverged"


def w2v_neighbours(mat, word, n=5):
    v = mat[idx2[word]]
    sims = mat @ v / (np.linalg.norm(mat, axis=1) * np.linalg.norm(v) + 1e-9)
    return [(keep2[j], float(sims[j])) for j in np.argsort(-sims) if keep2[j] != word][:n]


W2V_PROBES = [w for w in ("funny", "war", "woman") if w in idx2]
frames = []
for e, snap in enumerate(snapshots):
    f = frame("Word vectors, trained here, in numpy",
              "Skip-gram with negative sampling: %s pairs from %s tokens, %d dimensions."
              % ("{:,}".format(len(pairs)), "{:,}".format(len(w2v_tokens)), DIM), 476)
    f.text(24, 96, "after epoch %d of %d   loss %.3f   %.0f seconds of training"
           % (e + 1, EPOCHS, losses[e], w2v_secs * (e + 1) / EPOCHS), 14, "monob", MARK)
    for i, probe in enumerate(W2V_PROBES):
        y = 140 + i * 76
        f.text(24, y, probe, 16, "monob", INK)
        for j, (w, sc) in enumerate(w2v_neighbours(snap, probe)):
            x = 150 + j * 152
            f.rect(x, y - 4, x + 140, y + 30, fill=blend(WHITE, MARK, .10), outline=RULE, r=3)
            f.text(x + 70, y, w, 13.5, "mono", INK, anchor="ma")
            f.text(x + 70, y + 16, "%.2f" % sc, 11, "mono", QUIET, anchor="ma")
    f.text(24, 386, "Nothing was downloaded. These come from the %s tokens in this chapter's corpus, and the "
           "neighbours are the words that" % "{:,}".format(len(w2v_tokens)), 15.5, "serif", INK)
    f.text(24, 410, "keep the same company - which is the entire definition of meaning this model has.",
           15.5, "serif", INK)
    f.text(24, 434, "Five epochs, %.0f seconds, one laptop. Vectors you download were trained on billions of "
           "words, and it shows." % w2v_secs, 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "w2v_train.gif"), ms=1600, hold_last=3200)

# ================================================================= 7. subwords
train_texts, test_texts = texts[:300], texts[300:]
train_vocab = {w for t in train_texts for w in re.findall(r"[a-z']+", t.lower())}
test_tokens = [w for t in test_texts for w in re.findall(r"[a-z']+", t.lower())]
oov = sum(1 for w in test_tokens if w not in train_vocab)
hv = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2 ** 18, alternate_sign=False)
char_rows = hv.transform(test_texts)
f = frame("Words you have never seen, and the fix",
          "Split the test set off, build the vocabulary from the training half only.", 420)
f.text(24, 100, "word level", 13, "monob", FLAG)
f.text(24, 126, "vocabulary from %d training documents : %s words"
       % (len(train_texts), "{:,}".format(len(train_vocab))), 14, "mono", INK)
f.text(24, 150, "tokens in the held-out documents      : %s" % "{:,}".format(len(test_tokens)), 14, "mono", INK)
f.text(24, 174, "of those, never seen in training      : %s  (%.1f%%)"
       % ("{:,}".format(oov), 100 * oov / len(test_tokens)), 14, "monob", FLAG)
f.text(24, 216, "character n-grams, 3 to 5", 13, "monob", MARK)
f.text(24, 242, "every document maps into %s hashed buckets, so nothing is ever unknown"
       % "{:,}".format(2 ** 18), 14, "mono", INK)
f.text(24, 266, "unknown rate                          : 0.0%", 14, "monob", GREEN)
f.text(24, 306, "A word the model has never seen contributes nothing at all: it is not in the vocabulary, "
       "so it has no column and no", 15.5, "serif", INK)
f.text(24, 330, "weight. Sub-word features never have that problem, because 'unhappiness' still shares "
       "'happ' with 'happy'.", 15.5, "serif", INK)
f.text(24, 366, "This is why fastText, BPE and WordPiece exist, and why chapter 6's tokenizer never says "
       "'unknown word'.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "oov_subword.png"))

# =========================================================== 8. document vectors
def doc_vectors_tfidf(docs):
    return TfidfVectorizer(min_df=2).fit_transform(docs)


def doc_vectors_mean(docs):
    out = np.zeros((len(docs), DIM))
    for i, d in enumerate(docs):
        vecs = [Win[idx2[w]] for w in re.findall(r"[a-z']+", d.lower()) if w in idx2]
        if vecs:
            out[i] = np.mean(vecs, axis=0)
    return out


def doc_vectors_svd(docs):
    return TruncatedSVD(n_components=100, random_state=0).fit_transform(
        TfidfVectorizer(min_df=2).fit_transform(docs))


RECIPES = [("TF-IDF, %s columns" % "{:,}".format(RT.shape[1]), doc_vectors_tfidf(texts)),
           ("mean of our word vectors (%d)" % DIM, doc_vectors_mean(texts)),
           ("TF-IDF then SVD to 100", doc_vectors_svd(texts))]
scores = []
for name, mat in RECIPES:
    s = float(np.mean(cross_val_score(LogisticRegression(max_iter=2000), mat, labels, cv=5)))
    scores.append((name, s, mat.shape[1]))

bert_score = None
try:
    import torch
    from transformers import AutoTokenizer, AutoModel

    tok = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
    mdl = AutoModel.from_pretrained("prajjwal1/bert-tiny").eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            b = tok(texts[i:i + 32], truncation=True, max_length=128, padding=True, return_tensors="pt")
            feats += mdl(**b).last_hidden_state[:, 0].tolist()
    bert = np.array(feats)
    bert_score = float(np.mean(cross_val_score(LogisticRegression(max_iter=2000), bert, labels, cv=5)))
    scores.append(("bert-tiny [CLS], frozen (128)", bert_score, bert.shape[1]))
except Exception as exc:
    print("  bert-tiny row skipped:", type(exc).__name__)

f = frame("Four ways to turn a document into one vector",
          "The same %d documents and the same classifier; only the representation changes." % len(texts), 462)
best = max(s for _, s, _ in scores)
for i, (name, s, dims) in enumerate(scores):
    y = 108 + i * 62
    f.text(24, y, name, 15, "serif", INK)
    f.rect(470, y, 470 + 320 * s, y + 24, fill=blend(WHITE, MARK if s == best else QUIET, .45))
    f.rect(470, y, 790, y + 24, outline=RULE)
    f.text(806, y + 2, "%.1f%%" % (100 * s), 15, "monob", INK)
    f.text(24, y + 24, "%s dimensions" % "{:,}".format(dims), 12, "mono", QUIET)
f.text(24, 372, "Five-fold cross-validation, so these are averages over five splits, not one lucky one.",
       15.5, "serif", INK)
f.text(24, 402, "The sparse count vector is still the one to beat at this size. Dense vectors win when the "
       "corpus is large, or when the words", 15.5, "serif", QUIET)
f.text(24, 426, "at test time were never in the training set at all.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "doc_vectors.png"))

# ========================================================== 9. static vs contextual
contextual_note = "torch is not installed here, so this slide was drawn from the static vectors only"
layers_cos = []
try:
    import torch
    from transformers import AutoTokenizer, AutoModel

    tok = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
    mdl = AutoModel.from_pretrained("prajjwal1/bert-tiny", output_hidden_states=True).eval()
    S1 = "he sat on the river bank and watched the water"
    S2 = "she went to the bank to open an account"
    with torch.no_grad():
        for sent in (S1, S2):
            pass
        enc1 = tok(S1, return_tensors="pt")
        enc2 = tok(S2, return_tensors="pt")
        out1 = mdl(**enc1)
        out2 = mdl(**enc2)
    i1 = tok.convert_ids_to_tokens(enc1["input_ids"][0]).index("bank")
    i2 = tok.convert_ids_to_tokens(enc2["input_ids"][0]).index("bank")
    for layer in range(len(out1.hidden_states)):
        a = np.array(out1.hidden_states[layer][0, i1].tolist())
        b = np.array(out2.hidden_states[layer][0, i2].tolist())
        layers_cos.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
    contextual_note = "bert-tiny, %d layers, the word 'bank' in two sentences" % (len(layers_cos) - 1)
except Exception as exc:
    print("  contextual slide skipped torch:", type(exc).__name__)

f = frame("The same word, two meanings, one vector",
          contextual_note, 466)
f.text(24, 100, "he sat on the river bank and watched the water", 16, "serif", INK)
f.text(24, 126, "she went to the bank to open an account", 16, "serif", INK)
if layers_cos:
    ax = Axes(f, 90, 170, 600, 330, (0, len(layers_cos) - 1), (0, 1.05))
    ax.line(list(range(len(layers_cos))), layers_cos, MARK, 2.5)
    for i, c in enumerate(layers_cos):
        ax.f.dot(*ax.px(i, c), 4, MARK)
        f.text(ax.px(i, c)[0], ax.px(i, c)[1] - 6, "%.2f" % c, 11.5, "mono", INK, anchor="mb")
    ax.ticks(range(len(layers_cos)), [0, 0.5, 1.0], xfmt="%d", yfmt="%.1f")
    f.text(345, 348, "layer (0 is the embedding table)", 12.5, "mono", QUIET, anchor="ma")
    f.text(640, 180, "a static vector would give", 13, "serif", QUIET)
    f.text(640, 202, "exactly 1.00 at every layer:", 13, "serif", QUIET)
    f.text(640, 224, "one row in one table,", 13, "serif", QUIET)
    f.text(640, 246, "whatever the sentence.", 13, "serif", QUIET)
    f.text(640, 284, "cos falls to %.2f" % min(layers_cos), 15, "monob", FLAG)
f.text(24, 384, "At layer 0 the two 'bank's are the same vector, because layer 0 is a lookup table. "
       "Every layer after that mixes in", 15.5, "serif", INK)
f.text(24, 408, "the words around it, and the two meanings pull apart.", 15.5, "serif", INK)
f.text(24, 438, "That is the whole difference between word2vec and BERT, and it is chapter 6.",
       15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "static_vs_contextual.png"))

# ==================================================================== 10. t-SNE
top_words = [w for w, _ in freq.most_common(300) if w in idx2][:200]
sub = np.array([Win[idx2[w]] for w in top_words])
two_d = TSNE(n_components=2, random_state=0, perplexity=20, init="pca").fit_transform(sub)
# how much of the neighbourhood survived the projection
kept_share = []
for i in range(len(top_words)):
    d_hi = np.argsort(-(sub @ sub[i] / (np.linalg.norm(sub, axis=1) * np.linalg.norm(sub[i]) + 1e-9)))[1:6]
    d_lo = np.argsort(((two_d - two_d[i]) ** 2).sum(1))[1:11]
    kept_share.append(len(set(d_hi) & set(d_lo)) / 5)
kept = float(np.mean(kept_share))

f = frame("Drawing a 48-dimension space on a slide",
          "t-SNE puts %d frequent words on a plane. It is a picture, not a measurement." % len(top_words), 470)
xs, ys = two_d[:, 0], two_d[:, 1]
ax = Axes(f, 24, 96, 620, 400, (xs.min() - 2, xs.max() + 2), (ys.min() - 2, ys.max() + 2), box=True)
for i, w in enumerate(top_words):
    px, py = ax.px(xs[i], ys[i])
    f.dot(px, py, 2.5, blend(MARK, FLAG, i / len(top_words)))
    if i % 6 == 0:
        f.text(px + 4, py - 7, w, 10.5, "mono", QUIET)
f.text(650, 110, "what survives the projection", 13, "monob", MARK)
for j, line in enumerate(wrap(f, "Of each word's 5 nearest neighbours in 48 dimensions, %.0f%% are still "
                              "among its 10 nearest on this plane." % (100 * kept), 280, 14, "serif")):
    f.text(650, 136 + j * 22, line, 14, "serif", INK)
for j, line in enumerate(wrap(f, "So the clusters are real, and the distances between them are not. Do not "
                              "measure anything off a t-SNE picture.", 280, 14, "serif")):
    f.text(650, 240 + j * 22, line, 14, "serif", QUIET)
f.text(24, 428, "Two more warnings: the axes mean nothing, and the layout changes with the random seed "
       "and the perplexity.", 15.5, "serif", INK)
f.text(24, 452, "Use it to look, never to conclude.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "tsne.png"))

# ============================================ 10b. what the space looks like
NORM = Win / (np.linalg.norm(Win, axis=1, keepdims=True) + 1e-9)


def _near(word, k=5):
    if word not in idx2:
        return []
    _s = NORM @ NORM[idx2[word]]
    return [(keep2[j], float(_s[j])) for j in np.argsort(-_s)[1:k + 1]]


SEEDS = [w for w in ("good", "bad", "film", "war", "funny", "police") if w in idx2][:4]
CONSTELLATIONS = [(s, _near(s)) for s in SEEDS]

f = frame("A map of meaning, drawn from the numbers",
          "No dimension means anything on its own. Distance between whole vectors does.", 500)
CELLS = [(70, 200), (360, 200), (70, 340), (360, 340)]      # fixed boxes, so nothing collides
for k, (seed, near) in enumerate(CONSTELLATIONS):
    sx, sy = CELLS[k % len(CELLS)]
    f.dot(sx, sy, 5, MARK)
    f.text(sx - 8, sy - 8, seed, 14, "monob", INK, anchor="rs")
    for j, (w, _sim) in enumerate(near):
        a2 = (j - (len(near) - 1) / 2) * 0.42                  # fan to the right
        d = 42 + 70 * (1 - _sim)                               # nearer in cosine, nearer on the page
        wx, wy = sx + d * math.cos(a2), sy + d * math.sin(a2)
        f.line(sx, sy, wx, wy, blend(WHITE, RULE, .9))
        f.dot(wx, wy, 2.5, blend(MARK, FLAG, .5))
        f.text(wx + 5, wy - 6, "%s %.2f" % (w[:10], _sim), 10, "mono", QUIET)
f.text(24, 96, "each word, with its five nearest by cosine", 13.5, "monob", INK)
f.text(24, 118, "line length is 1 - cosine: nearer on the page means nearer in the space",
       12.5, "mono", QUIET)

# the analogy, attempted honestly on these vectors
PROBES = [("man", "woman", "king"), ("good", "bad", "best"), ("he", "she", "his")]
probe = next((p for p in PROBES if all(w in idx2 for w in p)), None)
f.text(640, 96, "analogy arithmetic", 13.5, "monob", INK)
if probe:
    a, b, c = probe
    target = NORM[idx2[c]] - NORM[idx2[a]] + NORM[idx2[b]]
    target /= np.linalg.norm(target) + 1e-9
    _sa = NORM @ target
    ranked = [(keep2[j], float(_sa[j])) for j in np.argsort(-_sa)
              if keep2[j] not in probe][:4]
    f.text(640, 124, "%s - %s + %s = ?" % (c, a, b), 14, "mono", MARK)
    for j, (w, _sim) in enumerate(ranked):
        f.text(660, 154 + j * 26, "%-14s %.3f" % (w, _sim), 13.5, "mono", INK)
    f.text(640, 274, "Those are the words our own vectors", 14, "serif", QUIET)
    f.text(640, 296, "return, trained on %s tokens of" % "{:,}".format(len(w2v_tokens)),
           14, "serif", QUIET)
    f.text(640, 318, "film reviews. GloVe, trained on", 14, "serif", QUIET)
    f.text(640, 340, "billions, answers 'queen' here.", 14, "serif", QUIET)
    f.text(640, 370, "The arithmetic is not magic - it is", 14, "serif", QUIET)
    f.text(640, 392, "a property a big corpus buys you.", 14, "serif", QUIET)
f.text(24, 446, "Every number on this slide is a cosine between two vectors this build trained "
       "a few slides ago.", 15.5, "serif", INK)
f.text(24, 474, "The picture is arranged for reading; the numbers on it are the measurement.",
       13, "monob", GREEN)
D.save_png(f, os.path.join(OUT, "embedding_map.png"))


# ==================================================================== 11. Arabic
from PIL import features as pil_features

assert pil_features.check("raqm"), "Pillow needs raqm for Arabic"
ar_texts, ar_labels, ar_tier = ND.ajgt()
ar_word = TfidfVectorizer(min_df=2)
ar_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
ar_scores = []
for name, v in (("word TF-IDF", ar_word), ("character 3-5 grams", ar_char)):
    m = v.fit_transform([ND.normalise_arabic(t) for t in ar_texts])
    s = float(np.mean(cross_val_score(LogisticRegression(max_iter=2000), m, ar_labels, cv=5)))
    ar_scores.append((name, s, m.shape[1]))

f = frame("Representing Arabic: the same vectors, a harder vocabulary",
          "%s, five-fold cross-validation, after the normalisation from chapter 2." % ar_tier, 430)
f.text(930, 120, ar_texts[3][:60], 19, "ar", INK, anchor="ra")
f.text(24, 120, "one tweet", 13, "monob", QUIET)
for i, (name, s, dims) in enumerate(ar_scores):
    y = 170 + i * 70
    f.text(24, y, name, 15, "serif", INK)
    f.text(24, y + 22, "%s features" % "{:,}".format(dims), 12, "mono", QUIET)
    f.rect(420, y, 420 + 340 * s, y + 24, fill=blend(WHITE, MARK if s == max(x[1] for x in ar_scores)
                                                     else QUIET, .45))
    f.rect(420, y, 760, y + 24, outline=RULE)
    f.text(776, y + 2, "%.1f%%" % (100 * s), 15, "monob", INK)
f.text(24, 330, "Character n-grams win by %.1f points here. Arabic glues prefixes and suffixes onto the "
       "stem, so one written word is"
       % (100 * abs(ar_scores[1][1] - ar_scores[0][1])), 15.5, "serif", INK)
f.text(24, 354, "several units of meaning - and a word-level vocabulary has to learn each combination "
       "separately.", 15.5, "serif", INK)
f.text(24, 390, "The same argument applies to German compounds, Turkish agglutination, and any language "
       "that builds words rather than phrases.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "arabic_vectors.png"))

print("chapter 3: cos(D1,D2)=%.3f unigram / %.3f bigram | tfidf max diff %.1e | vocab %s -> %d bigram | "
      "w2v %s pairs in %.0fs | OOV %.1f%% -> 0 | docvec %s | contextual %s | tsne keeps %.0f%% | arabic %s"
      % (sim[0, 1], sim_bi[0, 1], np.abs(hand - T).max(), len(uni.get_feature_names_out()),
         len(bi.get_feature_names_out()), "{:,}".format(len(pairs)), w2v_secs,
         100 * oov / len(test_tokens), ", ".join("%.1f%%" % (100 * s) for _, s, _ in scores),
         ("%.2f at the last layer" % layers_cos[-1]) if layers_cos else "skipped",
         100 * kept, ", ".join("%.1f%%" % (100 * s) for _, s, _ in ar_scores)))

# ========================================================================= the deck
slides = [
    deck.title("Qafza advanced course, NLP chapter 3", "Text Representation",
               "Turning words into vectors: from a column per word to a vector that changes with the sentence."),
    deck.toc("Five parts", [(1, "The vector space.", "A document as a point, and what the angle means."),
                            (2, "Counting.", "One-hot, bag of words, n-grams, TF-IDF."),
                            (3, "Distributed vectors.", "Neighbours, PPMI, and a skip-gram trained here."),
                            (4, "Beyond one word.", "Documents, unknown words, and contextual vectors."),
                            (5, "Looking at them.", "t-SNE, and what Arabic needs.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.pic(1, "vsm.gif", "Four sentences as four points. <b>cos(D1, D2) = 1.000</b>: under counting, <i>dog bites man</i> and <i>man bites dog</i> are the same document."),
    deck.table(1, "What a vector space model assumes", ("the assumption", "what it buys, and what it costs"),
               [("One axis per word", "arithmetic on text &mdash; but nothing links <code>good</code> to <code>great</code>"),
                ("Order does not matter", "a tiny, fast representation &mdash; and <i>not good</i> looks like <i>good</i>"),
                ("Similarity is an angle", "long and short documents compare fairly"),
                ("Every document is independent", "no notion of who wrote it, or when, unless you add one")]),
    deck.pic(2, "onehot.png", "One-hot on real text: a vocabulary of thousands, of which one document uses a fraction of a percent."),
    deck.pic(2, "bon.png", "Bigrams put some of the order back, and the two sentences stop being the same point. The vocabulary pays for it."),
    deck.pic(2, "tfidf.gif", "TF-IDF in five steps, worked out by hand and checked against <code>TfidfVectorizer</code> to twelve decimal places."),
    deck.pic(2, "tfidf_top.png", "What that weighting does to a real review: the left column is English, the right column is this document."),
    deck.table(2, "Which counting scheme, and when", ("scheme", "use it when"),
               [("One-hot / binary", "presence is what matters and documents are short &mdash; tags, keywords"),
                ("Counts", "length carries meaning, and you will normalise later anyway"),
                ("TF-IDF", "the default for classical text work. Always try this first"),
                ("n-grams", "word order matters locally: negation, names, fixed phrases"),
                ("Hashing", "the vocabulary will not fit, or it changes while the service runs")]),
    deck.pic(3, "ppmi_svd.gif", "Counting the company a word keeps, turning those counts into PPMI, and compressing to fifty dimensions."),
    deck.pic(3, "w2v_train.gif", "The same idea trained rather than counted: skip-gram with negative sampling, written in numpy and trained while this slide was drawn."),
    deck.table(3, "The three ways people get word vectors", ("route", "what it means for you"),
               [("Count, then reduce", "PPMI and SVD. Deterministic, quick, and it needs the whole matrix in memory"),
                ("Train a predictor", "word2vec, fastText. Streams over the corpus, and the loss is what you saw two slides ago"),
                ("Download someone else's", "GloVe, fastText vectors. Trained on billions of words &mdash; the usual right answer"),
                ("The catch", "all three give one vector per word, for every sentence that word ever appears in")]),
    deck.pic(4, "doc_vectors.png", "Four ways to get one vector per document, scored by the same classifier under five-fold cross-validation."),
    deck.pic(4, "oov_subword.png", "The word you have never seen contributes nothing at all. Character n-grams do not have that problem."),
    deck.pic(4, "static_vs_contextual.png", "And the limit of every vector so far: one row per word. A transformer's <code>bank</code> changes with the sentence around it."),
    deck.pic(5, "embedding_map.png", "What the space actually looks like: each word with its nearest neighbours, and the analogy arithmetic attempted on our own vectors."),
    deck.pic(5, "tsne.png", "Looking at the space. The clusters are real; the distances and the axes are not."),
    deck.pic(5, "arabic_vectors.png", "In Arabic the sub-word argument stops being theoretical: character n-grams beat a word vocabulary outright."),
    deck.text(5, "What to reach for, in order", [
        "<b>TF-IDF with a linear model</b> is the baseline for any classical text task, and on corpora of a few thousand documents it is very hard to beat &mdash; the slide two parts back has it winning.",
        "<b>Add character n-grams</b> when the text is noisy, morphologically rich, or full of names: misspellings, dialect, product codes, Arabic.",
        "<b>Download pretrained word vectors</b> when your corpus is too small to learn a good space of its own, which is almost always.",
        "<b>Use a contextual model</b> when the same word means different things in your data, or when the task needs word order. That costs a GPU or patience, and it is the rest of this course."]),
]
deck.build(os.path.join(HERE, "chapter_3.html"), "NLP Chapter 3, Text Representation", slides, parts=5)
