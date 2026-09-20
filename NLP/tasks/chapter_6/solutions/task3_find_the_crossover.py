# USAGE
# python3 solutions/task3_find_the_crossover.py
#
# NLP chapter 6, task 3 - the worked answer.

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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import nlp_data as ND

MODEL, MAXLEN = "prajjwal1/bert-tiny", 128
texts, labels, NAMES, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)
tok = AutoTokenizer.from_pretrained(MODEL)
print("%s: %d train available, %d test, %d classes" % (tier, len(Xtr), len(Xte), len(NAMES)))


def finetune_at(n, epochs=4):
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
def tfidf_at(n):
    vec = TfidfVectorizer(min_df=1, sublinear_tf=True)      # fitted on these n only
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr[:n]), ytr[:n])
    return clf.score(vec.transform(Xte), yte)


# ------------------- 2. Both curves -------------------
print("\n%-10s %12s %14s %10s %9s" % ("labels", "TF-IDF", "bert-tiny", "gap", "seconds"))
results = []
for n in SIZES:
    t0 = time.perf_counter()
    a, b = tfidf_at(n), finetune_at(n)
    results.append((n, a, b))
    print("%-10d %11.1f%% %13.1f%% %+9.1f %9.0f"
          % (n, 100 * a, 100 * b, 100 * (b - a), time.perf_counter() - t0))

# ------------------- The checks -------------------
small_gap = results[0][2] - results[0][1]
big_gap = results[-1][2] - results[-1][1]
print("\nat %d labels the pretrained model is %+.1f points" % (SIZES[0], 100 * small_gap))
print("at %d labels it is %+.1f points" % (SIZES[-1], 100 * big_gap))
assert small_gap > big_gap, "the pretrained model's advantage should shrink as labels are added"
assert results[-1][1] > results[0][1] + 0.2, "TF-IDF should improve a lot with more labels"
print("the advantage shrank by %.1f points across the range" % (100 * (small_gap - big_gap)))

# TODO 3, answered:
# With 300 labelled tickets I would say: probably not yet, and here is the measurement.
# This curve took two minutes of CPU to produce, and it is the answer for this task rather
# than for text in general. I would run exactly this on their 300 tickets: TF-IDF plus
# logistic regression, against a fine-tuned small model, at 50, 100, 200 and 300 labels,
# reporting the spread over three seeds because fine-tuning on small data is noisy.
#
# What would change the answer: short documents (a ticket title is a sentence, and the
# pretrained model's advantage is largest there), a specialised vocabulary that TF-IDF has
# only seen a few times, many classes with few examples each, or a labelling budget that
# is about to grow - in which case pick the model that wins at the size you will have in
# six months, not today.
#
# Two reasons other than accuracy to take the pretrained model anyway: it transfers, so
# the next task on the same tickets starts from a model that has already read them; and it
# gives you a sentence vector for free, which is what you need for near-duplicate
# detection, clustering and "show me similar tickets" - none of which TF-IDF does well on
# short text. Against that, put the latency, the memory, and the fact that someone has to
# keep a GPU or a CPU pool alive for it.
