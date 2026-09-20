# USAGE
# python3 02_finetune_bert_tiny.py
# python3 02_finetune_bert_tiny.py --epochs 6
#
# The same pretrained model, with its weights unfrozen. Four epochs, a laptop CPU, and
# about twenty seconds - because the model is 4 MB.

import argparse
import os
import sys
import time

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-e", "--epochs", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--max-length", type=int, default=128)
args = vars(ap.parse_args())

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    raise SystemExit("this script needs torch and transformers: pip install torch transformers")

texts, labels, names, tier = ND.newsgroups(subset="train")
Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.3, random_state=0, stratify=labels)

torch.manual_seed(0)                       # the classification head starts random
tok = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
mdl = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny", num_labels=len(names))
opt = torch.optim.AdamW(mdl.parameters(), lr=args["lr"])
print("model: bert-tiny, %s parameters, %d classes"
      % ("{:,}".format(sum(p.numel() for p in mdl.parameters())), len(names)))
print("train %d documents, %d tokens each at most\n" % (len(Xtr), args["max_length"]))

t0 = time.perf_counter()
for epoch in range(args["epochs"]):
    mdl.train()
    for i in range(0, len(Xtr), 16):
        batch = tok(Xtr[i:i + 16], truncation=True, max_length=args["max_length"],
                    padding=True, return_tensors="pt")
        # a list of numpy ints has no dtype torch can infer here, so cast to plain int
        targets = torch.tensor([int(v) for v in ytr[i:i + 16]])
        loss = mdl(**batch, labels=targets).loss
        loss.backward()
        opt.step()
        opt.zero_grad()

    mdl.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 32):
            batch = tok(Xte[i:i + 32], truncation=True, max_length=args["max_length"],
                        padding=True, return_tensors="pt")
            preds += mdl(**batch).logits.argmax(1).tolist()
    print("epoch %d   accuracy %.1f%%   %.0f s" % (epoch + 1, 100 * accuracy_score(yte, preds),
                                                   time.perf_counter() - t0))

print("\n" + classification_report(yte, preds, target_names=[n.split(".")[-1] for n in names]))
print("Compare that with the frozen number from the previous script, and with TF-IDF.")
print("Fine-tuning wins back most of the gap. Whether it passes TF-IDF depends on how much")
print("data you have and how much of each document the model is allowed to read.")
