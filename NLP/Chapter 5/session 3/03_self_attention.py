# USAGE
# python3 03_self_attention.py
# python3 03_self_attention.py -t "the bank raised the rate"
#
# Attention pointed at the sequence itself: four lines of arithmetic, checked against
# torch's own kernel, plus the mask that makes it a language model and the cost that
# makes long inputs expensive.

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("-t", "--text", default="the food was not good")
ap.add_argument("-d", "--width", type=int, default=16)
args = vars(ap.parse_args())

torch.manual_seed(0)
words = args["text"].split()
T, D = len(words), args["width"]

x = torch.randn(1, T, D)
Wq, Wk, Wv = (nn.Linear(D, D, bias=False) for _ in range(3))
q, k, v = Wq(x), Wk(x), Wv(x)

# ------------------- Self-attention, written out -------------------
scores = q @ k.transpose(-2, -1) / math.sqrt(D)        # every position against every position
weights = torch.softmax(scores, -1)                    # each row sums to 1
hand = weights @ v                                     # a weighted average of the values

torch_out = F.scaled_dot_product_attention(q, k, v)
gap = float((hand - torch_out).abs().max())
print("max difference from F.scaled_dot_product_attention: %.2e" % gap)
assert gap < 1e-5, "the hand version and torch's disagree"

row_sums = weights[0].sum(-1)
print("every row of the weight matrix sums to 1: %s" % " ".join("%.3f" % float(s) for s in row_sums))
assert float((row_sums - 1).abs().max()) < 1e-6

print("\nattention weights (untrained, so this is the shape of the computation, not knowledge)")
print("%-10s %s" % ("", " ".join("%6s" % w[:6] for w in words)))
for i, w in enumerate(words):
    print("%-10s %s" % (w[:10], " ".join("%6.2f" % float(weights[0, i, j]) for j in range(T))))

# ------------------- The mask that makes it a decoder -------------------
causal = torch.tril(torch.ones(T, T)).bool()
masked_scores = scores.masked_fill(~causal, float("-inf"))
masked = torch.softmax(masked_scores, -1) @ v
torch_masked = F.scaled_dot_product_attention(q, k, v, is_causal=True)
mask_gap = float((masked - torch_masked).abs().max())
print("\nwith a causal mask, max difference from torch's is_causal=True: %.2e" % mask_gap)
assert mask_gap < 1e-5, "the hand mask and torch's disagree"

mw = torch.softmax(masked_scores, -1)[0]
print("%-10s %s" % ("", " ".join("%6s" % w[:6] for w in words)))
for i, w in enumerate(words):
    print("%-10s %s" % (w[:10], " ".join("%6.2f" % float(mw[i, j]) for j in range(T))))
print("The upper triangle is exactly 0: position i cannot see position i+1, which is what")
print("lets one forward pass train on every position of the sentence at once.")

# ------------------- What it costs -------------------
print("\n%-10s %14s %14s" % ("length", "scores", "ms per forward"))
timings = {}
for n in (256, 512, 1024, 2048):
    xx = torch.randn(8, n, 64)
    for _ in range(3):                                      # warm up before the clock starts
        F.scaled_dot_product_attention(xx, xx, xx)
    t0 = time.perf_counter()
    for _ in range(5):
        F.scaled_dot_product_attention(xx, xx, xx)
    timings[n] = (time.perf_counter() - t0) / 5 * 1000
    print("%-10d %14s %14.1f" % (n, "{:,}".format(n * n), timings[n]))

grew = timings[2048] / timings[256]
print("\nEight times the length is 64 times the scores, and the measured time grew %.0f times."
      % grew)
print("The quadratic is not a theoretical worry, it is the bill: every long-context trick you")
print("will read about - sliding windows, sparse patterns, flash attention's tiling - is an")
print("answer to this table. At short lengths overhead hides it; by 2,048 positions it does not.")
print("\nWhat you get for it: no recurrence at all. Position 1 and position 1000 are one")
print("matrix multiply apart, not a thousand steps, and the whole sequence is computed in")
print("parallel. That is chapter 6.")
