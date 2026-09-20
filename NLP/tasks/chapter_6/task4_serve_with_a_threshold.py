# USAGE
# python3 task4_serve_with_a_threshold.py
#
# NLP chapter 6, task 4 - ship a model that knows when to keep quiet
# Fill in the TODOs. The worked answer is in solutions/task4_serve_with_a_threshold.py.

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

MODEL, MAXLEN, TARGET = "prajjwal1/bert-tiny", 128, 0.95
texts, labels, NAMES, tier = ND.newsgroups(subset="train")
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
# TODO 1: using pv and yval, find the lowest confidence threshold whose precision on the
#         documents it answers is at least TARGET. Precision here is: of the documents the
#         model did not decline, what fraction did it get right?
#         Print the coverage and precision at a few thresholds on the way.
threshold = None

# ------------------- 2. Check it on the test set -------------------
# TODO 2: apply that threshold to pt and yte. Print the coverage and the precision.
coverage = None
precision = None

# ------------------- The checks -------------------
if threshold is None or precision is None:
    print("fill in the TODOs above and these checks will run")
else:
    plain = float((pt.argmax(1) == np.array(yte)).mean())
    print("\nanswering everything: %.1f%%" % (100 * plain))
    print("answering %.0f%% at threshold %.2f: %.1f%% precision"
          % (100 * coverage, threshold, 100 * precision))
    assert precision > plain, "declining the uncertain cases should raise precision"
    assert coverage < 1.0, "a useful threshold declines something"
    print("declining %.0f%% of documents bought %.1f points of precision"
          % (100 * (1 - coverage), 100 * (precision - plain)))

# TODO 3: the precision you measured on the test set is probably below the one you chose on
#         validation. In a comment, say why, and what you would do about it before putting
#         this in front of users.

# TODO 4: write predict_one(text) that returns (class name, confidence) or
#         ("needs a human", confidence) when the confidence is under the threshold, and run
#         it on three documents from the test set - one it answers and one it declines.
