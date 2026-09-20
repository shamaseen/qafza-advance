# USAGE
# python3 solutions/task4_serve_with_a_threshold.py
#
# NLP chapter 6, task 4 - the worked answer.

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

MODEL, MAXLEN, TARGET = "prajjwal1/bert-tiny", 128, 0.95
texts, labels, NAMES, tier = ND.newsgroups(subset="train")
SHORT = [n.split(".")[-1] for n in NAMES]
Xtr, Xrest, ytr, yrest = train_test_split(texts, labels, test_size=0.4, random_state=0,
                                          stratify=labels)
Xval, Xte, yval, yte = train_test_split(Xrest, yrest, test_size=0.5, random_state=0,
                                        stratify=yrest)
print("%s: %d train, %d validation, %d test" % (tier, len(Xtr), len(Xval), len(Xte)))
if tier.startswith("TINY"):
    print("\nA threshold needs a validation set with something in it: this fallback has %d"
          % len(Xval))
    print("documents. Let sklearn fetch 20 newsgroups once, then run this again.")
    raise SystemExit(0)

tok = AutoTokenizer.from_pretrained(MODEL)
torch.manual_seed(0)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(NAMES))
opt = torch.optim.AdamW(model.parameters(), 1e-4)
for _ in range(4):
    model.train()
    for i in range(0, len(Xtr), 16):
        b = tok(Xtr[i:i + 16], truncation=True, max_length=MAXLEN, padding=True,
                return_tensors="pt")
        model(**b, labels=torch.tensor([int(v) for v in ytr[i:i + 16]])).loss.backward()
        opt.step()
        opt.zero_grad()
model.eval()


@torch.no_grad()
def probabilities(batch_texts):
    out = []
    for i in range(0, len(batch_texts), 32):
        b = tok(batch_texts[i:i + 32], truncation=True, max_length=MAXLEN, padding=True,
                return_tensors="pt")
        out.append(torch.softmax(model(**b).logits, -1))
    return torch.cat(out).numpy()


pv, pt = probabilities(Xval), probabilities(Xte)


# ------------------- 1. Find the threshold on validation -------------------
def coverage_precision(probs, truth, th):
    conf, pred = probs.max(1), probs.argmax(1)
    keep = conf >= th
    if keep.sum() == 0:
        return 0.0, 1.0
    return float(keep.mean()), float((pred[keep] == np.array(truth)[keep]).mean())


print("\n%-12s %10s %12s" % ("threshold", "coverage", "precision"))
threshold = None
for th in np.arange(0.0, 1.0, 0.05):
    cov, prec = coverage_precision(pv, yval, th)
    if cov == 0:
        break
    print("%-12.2f %9.1f%% %11.1f%%" % (th, 100 * cov, 100 * prec))
    if prec >= TARGET and threshold is None:
        threshold = float(th)                       # the lowest one that clears the target
print("chosen: %.2f" % threshold)

# ------------------- 2. Check it on the test set -------------------
coverage, precision = coverage_precision(pt, yte, threshold)

# ------------------- The checks -------------------
plain = float((pt.argmax(1) == np.array(yte)).mean())
print("\nanswering everything: %.1f%%" % (100 * plain))
print("answering %.0f%% at threshold %.2f: %.1f%% precision"
      % (100 * coverage, threshold, 100 * precision))
assert precision > plain, "declining the uncertain cases should raise precision"
assert coverage < 1.0, "a useful threshold declines something"
print("declining %.0f%% of documents bought %.1f points of precision"
      % (100 * (1 - coverage), 100 * (precision - plain)))

_, val_precision = coverage_precision(pv, yval, threshold)
print("\nvalidation promised %.1f%%, the test set gave %.1f%%"
      % (100 * val_precision, 100 * precision))

# TODO 3, answered:
# The threshold was chosen by looking at the validation set and picking the value that
# happened to clear the target on it, so it is fitted to that data and carries the same
# optimism as any other fitted parameter - more so, because it was picked at the point
# where the curve first crosses the line, which is exactly where the noise is. Before
# users see it: pick the threshold on cross-validated folds rather than one split, aim a
# little above the target so there is room to fall, and then keep measuring precision on a
# rolling window of production data. Chapter 2's drift figure is the other half of this:
# the threshold that held in January will not hold in June.


# ------------------- 4. The prediction function -------------------
def predict_one(text):
    p = probabilities([text])[0]
    conf = float(p.max())
    if conf < threshold:
        return "needs a human", conf
    return SHORT[int(p.argmax())], conf


answered = declined = None
for i in range(len(Xte)):
    label, conf = predict_one(Xte[i])
    if label == "needs a human" and declined is None:
        declined = (i, label, conf)
    elif label != "needs a human" and answered is None:
        answered = (i, label, conf)
    if answered and declined:
        break

print()
for i, label, conf in (answered, declined, (2, ) + predict_one(Xte[2])):
    print("%-14s confidence %.2f   true %-10s   %r"
          % (label, conf, SHORT[yte[i]], Xte[i].strip().replace("\n", " ")[:52]))
