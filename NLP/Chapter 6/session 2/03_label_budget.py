# USAGE
# python3 03_label_budget.py
# python3 03_label_budget.py --sizes 25 50 100 200 400
#
# The only question that decides whether to use a pretrained model: how many labels do you
# have? Both models are retrained from scratch at every point on the curve.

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
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-s", "--sizes", type=int, nargs="+", default=[50, 100, 200, 400, 800])
ap.add_argument("-e", "--epochs", type=int, default=4)
ap.add_argument("--max-length", type=int, default=128)
args = vars(ap.parse_args())

MODEL = "prajjwal1/bert-tiny"
texts, labels, NAMES, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
tok = AutoTokenizer.from_pretrained(MODEL)
MAXLEN = args["max_length"]
print("%s: %d training documents available, %d held out, %d classes"
      % (tier, len(Xtr), len(Xte), len(NAMES)))


def tfidf_at(n):
    vec = TfidfVectorizer(min_df=1, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr[:n]), ytr[:n])
    return clf.score(vec.transform(Xte), yte)


def finetune_at(n):
    torch.manual_seed(0)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(NAMES))
    opt = torch.optim.AdamW(model.parameters(), 1e-4)
    for _ in range(args["epochs"]):
        model.train()
        for i in range(0, n, 16):
            b = tok(Xtr[i:i + 16], truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt")
            loss = model(**b, labels=torch.tensor([int(v) for v in ytr[i:i + 16]])).loss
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
    return float(np.mean(np.array(preds) == np.array(yte)))


print("\n%-10s %12s %16s %10s %10s" % ("labels", "TF-IDF", "bert-tiny", "gap", "seconds"))
results = []
for n in args["sizes"]:
    t0 = time.perf_counter()
    a, b_ = tfidf_at(n), finetune_at(n)
    results.append((n, a, b_))
    print("%-10s %11.1f%% %15.1f%% %+9.1f %10.0f"
          % ("{:,}".format(n), 100 * a, 100 * b_, 100 * (b_ - a), time.perf_counter() - t0))

# ------------------- Where the lines cross -------------------
crossing = None
for (n1, a1, b1), (n2, a2, b2) in zip(results, results[1:]):
    if (b1 - a1) > 0 >= (b2 - a2):
        crossing = (n1, n2)
        break

print("\nAt %s labels the pretrained model is %+.1f points against TF-IDF."
      % ("{:,}".format(results[0][0]), 100 * (results[0][2] - results[0][1])))
print("At %s labels it is %+.1f."
      % ("{:,}".format(results[-1][0]), 100 * (results[-1][2] - results[-1][1])))
if crossing:
    print("The lines cross between %s and %s labelled documents, on this task, with this model."
          % ("{:,}".format(crossing[0]), "{:,}".format(crossing[1])))
else:
    print("They did not cross in this range - run it with more sizes to find where they do.")

print("\nThat crossover is the decision, and it is cheap to measure: a few minutes of CPU")
print("before you commit to an architecture. It moves with the model (a bigger one holds its")
print("lead further), with document length, and with how specialised your vocabulary is.")
print("\nWhat the curve does not show: the pretrained model's other advantages - it handles")
print("words TF-IDF never saw, it transfers to a second task, and it gives you a sentence")
print("vector. If you only need this one number on this one task, read the table and pick.")
