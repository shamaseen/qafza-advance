# USAGE
# python3 task3_find_the_crossover.py
#
# NLP chapter 6, task 3 - decide with a measurement, not a preference
# Fill in the TODOs. The worked answer is in solutions/task3_find_the_crossover.py.
#
# Takes under a minute: it fine-tunes a small transformer four times.

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

MODEL, MAXLEN = "prajjwal1/bert-tiny", 128
texts, labels, NAMES, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
tok = AutoTokenizer.from_pretrained(MODEL)
print("%s: %d train available, %d test, %d classes" % (tier, len(Xtr), len(Xte), len(NAMES)))


def finetune_at(n, epochs=4):
    """Fine-tune on the first n training documents and score on the whole test set."""
    torch.manual_seed(0)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(NAMES))
    opt = torch.optim.AdamW(model.parameters(), 1e-4)
    for _ in range(epochs):
        model.train()
        for i in range(0, n, 16):
            b = tok(Xtr[i:i + 16], truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt")
            model(**b, labels=torch.tensor([int(v) for v in ytr[i:i + 16]])).loss.backward()
            opt.step()
            opt.zero_grad()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 32):
            b = tok(Xte[i:i + 32], truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt")
            preds += model(**b).logits.argmax(1).tolist()
    return float(np.mean(np.array(preds) == np.array(yte)))


SIZES = (50, 100, 200, 400)

SIZES = tuple(n for n in SIZES if n <= len(Xtr)) or (len(Xtr),)   # never ask for more than there is
if tier.startswith("TINY"):
    print("\n%s: %d training documents. This curve needs a real corpus - the fallback"
          % (tier, len(Xtr)))
    print("cannot show a crossover that is not there. Let sklearn fetch 20 newsgroups")
    print("(it needs the network once) and run this again.")
    raise SystemExit(0)

# ------------------- 1. The TF-IDF side of the curve -------------------
# TODO 1: write tfidf_at(n): fit TfidfVectorizer(min_df=1, sublinear_tf=True) and
#         LogisticRegression on Xtr[:n], ytr[:n], and return the accuracy on Xte, yte.
#         Careful: fit the vectoriser on the n documents only, not on everything.
def tfidf_at(n):
    return 0.0


# ------------------- 2. Both curves -------------------
# TODO 2: for each n in SIZES, print n, tfidf_at(n), finetune_at(n) and the gap.
results = []

# ------------------- The checks -------------------
if not results:
    print("fill in the TODOs above and these checks will run")
else:
    small_gap = results[0][2] - results[0][1]
    big_gap = results[-1][2] - results[-1][1]
    print("\nat %d labels the pretrained model is %+.1f points" % (SIZES[0], 100 * small_gap))
    print("at %d labels it is %+.1f points" % (SIZES[-1], 100 * big_gap))
    assert small_gap > big_gap, \
        "the pretrained model's advantage should shrink as labels are added"
    assert results[-1][1] > results[0][1] + 0.2, "TF-IDF should improve a lot with more labels"
    print("the advantage shrank by %.1f points across the range" % (100 * (small_gap - big_gap)))

# TODO 3: in a comment, answer this: your manager has 300 labelled tickets and asks whether
#         to use a transformer. What do you tell them, what would you measure first, and
#         what would change your answer? Name two things other than accuracy that might
#         still make the pretrained model the right choice.
