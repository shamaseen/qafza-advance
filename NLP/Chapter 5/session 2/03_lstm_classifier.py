# USAGE
# python3 03_lstm_classifier.py
# python3 03_lstm_classifier.py --epochs 12 --max-length 400
#
# Three models on one split: TF-IDF, embeddings with no order at all, and an LSTM. The
# ranking is not the one the architecture diagrams suggest, and the reason is measurable.

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-e", "--epochs", type=int, default=8)
ap.add_argument("--max-length", type=int, default=200)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--width", type=int, default=32, help="embedding width")
args = vars(ap.parse_args())

texts, labels, tier = ND.movie_reviews(n_per_class=1000)
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("%s: %d train, %d test\n" % (tier, len(Xtr), len(Xte)))

# ------------------- 1. The baseline every model has to beat -------------------
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
t0 = time.perf_counter()
lr = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
tfidf = (lr.score(vec.transform(Xte), yte), time.perf_counter() - t0, len(vec.vocabulary_) + 1)
print("TF-IDF + logistic regression   %.1f%%   %.1f s" % (100 * tfidf[0], tfidf[1]))

# ------------------- Vocabulary and padded batches -------------------
MAXLEN = args["max_length"]
counts = {}
for t in Xtr:
    for w in t.lower().split():
        counts[w] = counts.get(w, 0) + 1
vocab = ["<pad>", "<unk>"] + sorted([w for w, c in counts.items() if c >= 2])
index = {w: i for i, w in enumerate(vocab)}


def encode(batch_texts):
    rows = [[index.get(w, 1) for w in t.lower().split()[:MAXLEN]] for t in batch_texts]
    lengths = torch.tensor([max(len(r), 1) for r in rows])
    out = torch.zeros(len(rows), int(lengths.max()), dtype=torch.long)     # 0 is <pad>
    for r, row in enumerate(rows):
        out[r, :len(row)] = torch.tensor(row)
    return out, lengths


class MeanPool(nn.Module):
    """No recurrence at all: average the word vectors, ignoring order completely."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab), args["width"], padding_idx=0)
        self.out = nn.Linear(args["width"], 2)

    def forward(self, x, lengths):
        e = self.emb(x) * (x != 0).float().unsqueeze(2)      # padding contributes nothing
        return self.out(e.sum(1) / lengths.unsqueeze(1).float())


class LSTMReader(nn.Module):
    """Reads the review in order and classifies from the final state."""

    def __init__(self):
        super().__init__()
        hid = args["hidden"]
        self.emb = nn.Embedding(len(vocab), args["width"], padding_idx=0)
        self.lstm = nn.LSTM(args["width"], hid, batch_first=True)
        with torch.no_grad():                                # the forget gate starts open
            self.lstm.bias_ih_l0[hid:2 * hid].fill_(1.0)
        self.out = nn.Linear(hid, 2)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), lengths, batch_first=True,
                                                   enforce_sorted=False)
        _, (h, _) = self.lstm(packed)                        # packed, so padding is never read
        return self.out(h[-1])


def train(make):
    torch.manual_seed(0)
    model = make()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    x_te, len_te = encode(Xte)
    y_te = torch.tensor(yte)
    t0 = time.perf_counter()
    acc = 0.0
    for epoch in range(args["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 32):
            rows = perm[i:i + 32].tolist()
            x, lengths = encode([Xtr[r] for r in rows])
            loss = F.cross_entropy(model(x, lengths), torch.tensor([ytr[r] for r in rows]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(x_te, len_te).argmax(1) == y_te).float().mean())
        print("  epoch %2d  test %.1f%%" % (epoch + 1, 100 * acc))
    return acc, time.perf_counter() - t0, sum(p.numel() for p in model.parameters())


print("\nmean-pooled embeddings, %s words in the vocabulary" % "{:,}".format(len(vocab)))
pooled = train(MeanPool)
print("\nLSTM over the same embeddings")
lstm = train(LSTMReader)

# ------------------- The scoreboard -------------------
print("\n%-30s %9s %9s %12s" % ("", "accuracy", "seconds", "parameters"))
for name, (acc, secs, params) in (("TF-IDF + logistic regression", tfidf),
                                  ("mean-pooled embeddings", pooled),
                                  ("LSTM over embeddings", lstm)):
    print("%-30s %8.1f%% %9.1f %12s" % (name, 100 * acc, secs, "{:,}".format(params)))

# ------------------- What that actually says -------------------
print("\nThe LSTM scored %.1f%% and mean pooling, which cannot see word order at all, scored "
      "%.1f%%." % (100 * lstm[0], 100 * pooled[0]))
print("Reading in order changed the score by %+.1f points, at %.0f times the training time."
      % (100 * (lstm[0] - pooled[0]), lstm[1] / max(pooled[1], 1e-9)))
print("The linear model beat both, by %.1f points over the LSTM, in %.1f seconds."
      % (100 * (tfidf[0] - lstm[0]), tfidf[1]))
print("\nThe bottleneck is not the recurrence, it is the embeddings: %s word vectors of width %d"
      % ("{:,}".format(len(vocab)), args["width"]))
print("are being learned from %d documents, and most words appear a handful of times. TF-IDF"
      % len(Xtr))
print("does not have that problem because it does not learn a representation at all.")
print("\nTwo ways out, and the course takes both: start from word vectors trained on a large")
print("corpus (chapter 3), or start from a whole pretrained model (chapter 6). An LSTM is")
print("worth its cost when order carries the label - tagging, parsing, generation - or when")
print("you have enough labelled text to learn the representation from.")
