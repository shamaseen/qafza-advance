# USAGE
# python3 solutions/task3_attention_by_hand.py
#
# NLP chapter 5, task 3 - the worked answer.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
WORDS = "the food was not good".split()
T, D = len(WORDS), 16

x = torch.randn(1, T, D)
with torch.no_grad():                       # nothing here is trained, so no gradients
    q, k, v = (nn.Linear(D, D, bias=False)(x) for _ in range(3))

# ------------------- 1. Attention, from the formula -------------------
scores = q @ k.transpose(-2, -1) / math.sqrt(D)
weights = torch.softmax(scores, -1)
mine = weights @ v

# ------------------- 2. The checks -------------------
reference = F.scaled_dot_product_attention(q, k, v)
gap = float((mine - reference).abs().max())
print("max difference from F.scaled_dot_product_attention: %.2e" % gap)
assert gap < 1e-5, "your attention and torch's do not agree"

row_sums = weights[0].sum(-1)
print("row sums: %s" % " ".join("%.4f" % float(s) for s in row_sums))
assert float((row_sums - 1).abs().max()) < 1e-6, "every row of the weights must sum to 1"
print("matches torch, and every row is a distribution")

# ------------------- 3. The causal mask -------------------
causal = torch.tril(torch.ones(T, T)).bool()
masked_weights = torch.softmax(scores.masked_fill(~causal, float("-inf")), -1)
masked = masked_weights @ v

ref_masked = F.scaled_dot_product_attention(q, k, v, is_causal=True)
assert float((masked - ref_masked).abs().max()) < 1e-5, "your mask and torch's do not agree"
print("causal mask matches torch")

print("\nmasked weights, one row per position")
print("%-8s %s" % ("", " ".join("%6s" % w[:6] for w in WORDS)))
for i, w in enumerate(WORDS):
    print("%-8s %s" % (w[:8], " ".join("%6.2f" % float(masked_weights[0, i, j]) for j in range(T))))

# ------------------- 3b. What the scaling is for -------------------
print("\n%-8s %14s %14s" % ("width", "max weight, /sqrt(D)", "max weight, raw"))
for width in (16, 64, 256, 1024):
    torch.manual_seed(1)
    xx = torch.randn(1, T, width)
    with torch.no_grad():
        qq, kk = (nn.Linear(width, width, bias=False)(xx) for _ in range(2))
    raw = qq @ kk.transpose(-2, -1)
    scaled_max = float(torch.softmax(raw / math.sqrt(width), -1).max())
    raw_max = float(torch.softmax(raw, -1).max())
    print("%-8d %20.3f %14.3f" % (width, scaled_max, raw_max))

# TODO 3, answered:
# (a) Softmax normalises whatever it is given. If you zero the weights after the softmax,
#     the rows no longer sum to 1 - an early position, with most of its row zeroed, would
#     keep only a fraction of its attention and the output would be scaled down by an
#     amount that depends on the position. Setting the scores to -inf first means
#     exp(-inf) = 0 goes into the sum itself, so the remaining weights renormalise to 1.
# (b) A dot product of two D-dimensional vectors of unit-ish entries has a standard
#     deviation that grows like sqrt(D). Without the division the scores spread out as D
#     grows, the softmax saturates - one weight near 1, the rest near 0, as the table above
#     shows - and a saturated softmax has a gradient near zero, so nothing learns. Dividing
#     by sqrt(D) keeps the spread of the scores roughly constant in D, which is the whole
#     reason the "scaled" is in the name.
