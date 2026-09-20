# USAGE
# python3 03_ship_it.py
# python3 03_ship_it.py --target-precision 0.98
#
# The last mile: a threshold that buys precision by answering less often, a saved model
# that reloads to the same predictions, and the numbers to hand whoever operates it.

import argparse
import os
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-p", "--target-precision", type=float, default=0.95)
ap.add_argument("-e", "--epochs", type=int, default=4)
ap.add_argument("--max-length", type=int, default=128)
args = vars(ap.parse_args())

MODEL = "prajjwal1/bert-tiny"
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "router_model")

texts, labels, NAMES, tier = ND.newsgroups(subset="train")
SHORT = [n.split(".")[-1] for n in NAMES]
Xtr, Xrest, ytr, yrest = train_test_split(texts, labels, test_size=0.4, random_state=0,
                                          stratify=labels)
# a threshold picked on the test set is a threshold that will not hold in production
Xval, Xte, yval, yte = train_test_split(Xrest, yrest, test_size=0.5, random_state=0,
                                        stratify=yrest)
print("%s: %d train, %d validation (for the threshold), %d test" % (tier, len(Xtr), len(Xval),
                                                                    len(Xte)))

tok = AutoTokenizer.from_pretrained(MODEL)
torch.manual_seed(0)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(NAMES))
opt = torch.optim.AdamW(model.parameters(), 1e-4)

t0 = time.perf_counter()
for _ in range(args["epochs"]):
    model.train()
    for i in range(0, len(Xtr), 16):
        b = tok(Xtr[i:i + 16], truncation=True, max_length=args["max_length"], padding=True,
                return_tensors="pt")
        model(**b, labels=torch.tensor([int(v) for v in ytr[i:i + 16]])).loss.backward()
        opt.step()
        opt.zero_grad()
print("fine-tuned in %.0f s" % (time.perf_counter() - t0))


@torch.no_grad()
def probabilities(batch_texts, m=None):
    m = m or model
    m.eval()
    out = []
    for i in range(0, len(batch_texts), 32):
        b = tok(batch_texts[i:i + 32], truncation=True, max_length=args["max_length"],
                padding=True, return_tensors="pt")
        out.append(torch.softmax(m(**b).logits, -1))
    return torch.cat(out).numpy()


# ------------------- 1. Pick the threshold on validation -------------------
pv = probabilities(Xval)
conf_v, pred_v = pv.max(1), pv.argmax(1)
print("\n%-12s %10s %12s" % ("threshold", "coverage", "precision"))
chosen = None
for th in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    keep = conf_v >= th
    if keep.sum() == 0:
        continue
    cov = keep.mean()
    prec = float((pred_v[keep] == np.array(yval)[keep]).mean())
    print("%-12.2f %9.1f%% %11.1f%%" % (th, 100 * cov, 100 * prec))
    if prec >= args["target_precision"] and chosen is None:
        chosen = (th, cov, prec)

if chosen is None:
    chosen = (0.0, 1.0, float((pred_v == np.array(yval)).mean()))
    print("\nNo threshold reached %.0f%% precision on validation - reporting the unfiltered model."
          % (100 * args["target_precision"]))
else:
    print("\nchosen threshold %.2f: answers %.0f%% of documents at %.1f%% precision on validation"
          % (chosen[0], 100 * chosen[1], 100 * chosen[2]))

# ------------------- 2. Does it hold on data it has never seen? -------------------
pt = probabilities(Xte)
conf_t, pred_t = pt.max(1), pt.argmax(1)
keep = conf_t >= chosen[0]
cov_t = keep.mean()
prec_t = float((pred_t[keep] == np.array(yte)[keep]).mean()) if keep.sum() else 0.0
plain = float((pred_t == np.array(yte)).mean())
print("\non the test set: %.1f%% accuracy answering everything, %.1f%% precision answering %.0f%%"
      % (100 * plain, 100 * prec_t, 100 * cov_t))
print("The %.0f%% it declines go to a person. That is usually the difference between a model"
      % (100 * (1 - cov_t)))
print("that can be deployed and one that cannot.")
print("\nNote the gap: validation promised %.1f%% precision and the test set delivered %.1f%%."
      % (100 * chosen[2], 100 * prec_t))
print("A threshold is fitted to data like any other parameter, so it generalises like one.")
print("Re-measure it on a rolling window in production, not once at launch.")

# ------------------- 3. Save it, reload it, check it is the same -------------------
if os.path.exists(OUTDIR):
    shutil.rmtree(OUTDIR)
model.save_pretrained(OUTDIR)
tok.save_pretrained(OUTDIR)
size_mb = sum(os.path.getsize(os.path.join(OUTDIR, f)) for f in os.listdir(OUTDIR)) / 1e6

reloaded = AutoModelForSequenceClassification.from_pretrained(OUTDIR)
p_reload = probabilities(Xte[:64], reloaded)
gap = float(np.abs(p_reload - pt[:64]).max())
print("\nsaved to %s (%.1f MB), reloaded, largest probability difference %.1e"
      % (os.path.basename(OUTDIR), size_mb, gap))
assert gap < 1e-5, "a reloaded model must predict what the saved one predicted"

print("\nWhat to hand over with the model:")
print("  the threshold %.2f and what it was chosen for (precision %.0f%%)"
      % (chosen[0], 100 * args["target_precision"]))
print("  the coverage it implies: %.0f%% answered, %.0f%% to a human"
      % (100 * cov_t, 100 * (1 - cov_t)))
print("  the tokenizer, in the same directory - the weights are meaningless without it")
print("  the max length %d, because a longer document is silently truncated" % args["max_length"])
print("  the date and the data it was trained on, so drift can be measured against it")
print("\nChapter 2 measured what drift does to a score. This is the other half: a model you")
print("can re-measure, because everything it depends on was written down with it.")
shutil.rmtree(OUTDIR)                          # the script leaves nothing behind
