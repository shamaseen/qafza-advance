# USAGE
# python3 01_latency_and_size.py
# python3 01_latency_and_size.py --max-length 256
#
# What the model costs to run, measured: batch size, sequence length, and the one line of
# quantisation - including why it saves much less here than the blog posts promise.

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import nlp_data as ND

ap = argparse.ArgumentParser()
ap.add_argument("-m", "--model", default="prajjwal1/bert-tiny")
ap.add_argument("--max-length", type=int, default=128)
args = vars(ap.parse_args())

texts, labels, names, tier = ND.newsgroups(subset="train")
tok = AutoTokenizer.from_pretrained(args["model"])
model = AutoModelForSequenceClassification.from_pretrained(args["model"], num_labels=4)
model.eval()
params = sum(p.numel() for p in model.parameters())
print("%s: %s parameters, %.1f MB in float32" % (args["model"], "{:,}".format(params),
                                                 params * 4 / 1e6))


def timed(m, batch_texts, maxlen, repeats=3):
    b = tok(batch_texts, truncation=True, max_length=maxlen, padding="max_length",
            return_tensors="pt")
    with torch.no_grad():
        m(**b)                                          # warm up
        t0 = time.perf_counter()
        for _ in range(repeats):
            m(**b)
    return (time.perf_counter() - t0) / repeats / len(batch_texts) * 1000


# ------------------- 1. Batch size -------------------
print("\nmilliseconds per document, length %d" % args["max_length"])
print("%-12s %16s" % ("batch size", "ms / document"))
per_batch = {}
for bs in (1, 8, 32, 64):
    per_batch[bs] = timed(model, texts[:bs], args["max_length"])
    print("%-12d %16.2f" % (bs, per_batch[bs]))
best_bs = min(per_batch, key=per_batch.get)
print("One document at a time wastes the hardware: %.2f ms against %.2f at a batch of %d."
      % (per_batch[1], per_batch[best_bs], best_bs))
print("It stops helping somewhere - find your own best batch size, do not assume bigger wins.")

# ------------------- 2. Sequence length -------------------
print("\nmilliseconds per document, batch of 32")
print("%-12s %16s %14s" % ("max length", "ms / document", "vs 32 tokens"))
base = None
for n in (32, 64, 128, 256):
    ms = timed(model, texts[:32], n)
    base = base or ms
    print("%-12d %16.2f %13.1fx" % (n, ms, ms / base))
print("Cost grows faster than length, because attention scores every pair. Truncating is the")
print("cheapest speed-up there is - measure how much signal it actually costs before you pay")
print("for the longer window.")

# ------------------- 3. Quantisation, in one line -------------------
qmodel = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def size_mb(m):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_size_probe.pt")
    torch.save(m.state_dict(), path)
    mb = os.path.getsize(path) / 1e6
    os.remove(path)
    return mb


float_ms = timed(model, texts[:32], args["max_length"])
int8_ms = timed(qmodel, texts[:32], args["max_length"])
b = tok(texts[:32], truncation=True, max_length=args["max_length"], padding=True,
        return_tensors="pt")
with torch.no_grad():
    agree = float((model(**b).logits.argmax(1) == qmodel(**b).logits.argmax(1)).float().mean())

print("\n%-22s %10s %14s %16s" % ("", "size MB", "ms / document", "same prediction"))
print("%-22s %10.1f %14.2f %16s" % ("float32", size_mb(model), float_ms, "-"))
print("%-22s %10.1f %14.2f %15.0f%%" % ("dynamic int8", size_mb(qmodel), int8_ms, 100 * agree))
emb = sum(p.numel() for n, p in model.named_parameters() if "embeddings" in n)
print("\ntorch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)")
print("One line, no retraining, and every linear layer's weights become 8-bit.")
print("\nIt saved %.0f%% of the file, not the 75%% you were promised, and the reason is in the"
      % (100 * (1 - size_mb(qmodel) / size_mb(model))))
print("parameter count: %s of %s parameters - %.0f%% - are the embedding table, which"
      % ("{:,}".format(emb), "{:,}".format(params), 100 * emb / params))
print("quantize_dynamic does not touch. On a small model the vocabulary is the model.")
print("Check what your weights are actually spent on before optimising the wrong half.")
print("\nThis model is untrained beyond its head, so the agreement number above only says the")
print("two behave alike - run it again after fine-tuning to see the real cost in accuracy,")
print("which on a real task is usually under a point.")

print("\nThe three numbers to put in front of whoever is paying: accuracy, milliseconds per")
print("document at your batch size, and megabytes of memory. A model that is two points")
print("better and ten times slower is a different product, not a better one.")
