# USAGE
# python3 02_frozen_vs_finetuned.py
# python3 02_frozen_vs_finetuned.py --epochs 6 --max-length 256
#
# The three ways to use a pretrained model, on one split, with the clock running: features
# out of a frozen model, the whole model fine-tuned, and TF-IDF refusing to go away.

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-m", "--model", default="prajjwal1/bert-tiny")
ap.add_argument("-e", "--epochs", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--max-length", type=int, default=128)
args = vars(ap.parse_args())

texts, labels, NAMES, tier = ND.newsgroups(subset="train")
SHORT = [n.split(".")[-1] for n in NAMES]
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
print("%s: %d train, %d test, %d classes" % (tier, len(Xtr), len(Xte), len(NAMES)))

tok = AutoTokenizer.from_pretrained(args["model"])
MAXLEN = args["max_length"]

# ------------------- 1. TF-IDF, the number to beat -------------------
t0 = time.perf_counter()
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
lr = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
tfidf = (lr.score(vec.transform(Xte), yte), time.perf_counter() - t0)
print("\nTF-IDF + logistic regression      %.1f%%   %.1f s" % (100 * tfidf[0], tfidf[1]))

# ------------------- 2. Frozen: the model as a feature extractor -------------------
encoder = AutoModel.from_pretrained(args["model"])
encoder.eval()


def features(batch_texts, pool):
    out = []
    with torch.no_grad():
        for i in range(0, len(batch_texts), 32):
            b = tok(batch_texts[i:i + 32], truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt")
            h = encoder(**b).last_hidden_state
            if pool == "cls":
                out.append(h[:, 0])
            else:                                   # mean over the real tokens only
                m = b["attention_mask"].unsqueeze(-1).float()
                out.append((h * m).sum(1) / m.sum(1))
    return torch.cat(out).numpy()


frozen = {}
for pool in ("cls", "mean"):
    t0 = time.perf_counter()
    clf = LogisticRegression(max_iter=2000).fit(features(Xtr, pool), ytr)
    frozen[pool] = (clf.score(features(Xte, pool), yte), time.perf_counter() - t0)
    print("frozen %-4s + logistic regression %.1f%%   %.1f s"
          % (pool, 100 * frozen[pool][0], frozen[pool][1]))
gap_pool = abs(frozen["cls"][0] - frozen["mean"][0])
print("%s pooling came out ahead here, by %.1f points - which is noise. Neither is a document"
      % ("[CLS]" if frozen["cls"][0] > frozen["mean"][0] else "mean", 100 * gap_pool))
print("representation yet: [CLS] only means something after a task has trained it to.")

# ------------------- 3. Fine-tuned: every weight moves -------------------
torch.manual_seed(0)
model = AutoModelForSequenceClassification.from_pretrained(args["model"], num_labels=len(NAMES))
opt = torch.optim.AdamW(model.parameters(), args["lr"])
print("\nfine-tuning %s parameters, %d epochs, lr %g"
      % ("{:,}".format(sum(p.numel() for p in model.parameters())), args["epochs"], args["lr"]))

t0 = time.perf_counter()
for epoch in range(args["epochs"]):
    model.train()
    order = np.random.RandomState(epoch).permutation(len(Xtr))
    for i in range(0, len(Xtr), 16):
        rows = order[i:i + 16]
        b = tok([Xtr[r] for r in rows], truncation=True, max_length=MAXLEN, padding=True,
                return_tensors="pt")
        loss = model(**b, labels=torch.tensor([int(ytr[r]) for r in rows])).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 32):
            b = tok(Xte[i:i + 32], truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt")
            preds += model(**b).logits.argmax(1).tolist()
    acc = float(np.mean(np.array(preds) == np.array(yte)))
    print("  epoch %d   %.1f%%   (%.0f s)" % (epoch + 1, 100 * acc, time.perf_counter() - t0))
tuned = (acc, time.perf_counter() - t0)

# ------------------- The scoreboard -------------------
print("\n%-34s %9s %9s" % ("", "accuracy", "seconds"))
rows = [("TF-IDF + logistic regression", tfidf), ("frozen [CLS] + logistic regression", frozen["cls"]),
        ("frozen mean + logistic regression", frozen["mean"]), ("fine-tuned end to end", tuned)]
for name, (acc_, secs_) in rows:
    print("%-34s %8.1f%% %9.1f" % (name, 100 * acc_, secs_))

best = max(rows, key=lambda r: r[1][0])
print("\nbest here: %s at %.1f%%" % (best[0], 100 * best[1][0]))
print(classification_report(yte, preds, target_names=SHORT, digits=3))

print("Fine-tuning beats frozen features by %.1f points, because a frozen 4 MB model was never"
      % (100 * (tuned[0] - frozen["cls"][0])))
print("asked to make these four classes separable. Whether it beats TF-IDF depends on how much")
print("labelled data you have - which is the next script, measured rather than argued.")
