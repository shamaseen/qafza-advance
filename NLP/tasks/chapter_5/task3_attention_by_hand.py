# USAGE
# python3 task3_attention_by_hand.py
#
# NLP chapter 5, task 3 - scaled dot-product attention, and the mask
# Fill in the TODOs. The worked answer is in solutions/task3_attention_by_hand.py.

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
# TODO 1: compute softmax(q @ k.T / sqrt(D)) @ v.
#         Watch the transpose: q and k are (1, T, D), so you want k.transpose(-2, -1).
#         Keep the weight matrix as well as the output - the next steps need it.
weights = None
mine = None

# ------------------- 2. The checks -------------------
if mine is None:
    print("fill in TODO 1 above and these checks will run")
else:
    reference = F.scaled_dot_product_attention(q, k, v)
    gap = float((mine - reference).abs().max())
    print("max difference from F.scaled_dot_product_attention: %.2e" % gap)
    assert gap < 1e-5, "your attention and torch's do not agree"

    row_sums = weights[0].sum(-1)
    print("row sums: %s" % " ".join("%.4f" % float(s) for s in row_sums))
    assert float((row_sums - 1).abs().max()) < 1e-6, "every row of the weights must sum to 1"
    print("matches torch, and every row is a distribution")

# ------------------- 3. The causal mask -------------------
# TODO 2: build the mask that stops a position seeing the ones after it. Set the scores
#         above the diagonal to float("-inf") *before* the softmax - not the weights after
#         it - then check your result against
#         F.scaled_dot_product_attention(q, k, v, is_causal=True).
#         torch.tril is the one-liner you want for the mask itself.
masked = None

if masked is not None:
    ref_masked = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert float((masked - ref_masked).abs().max()) < 1e-5, "your mask and torch's do not agree"
    print("causal mask matches torch")

# TODO 3: in a comment, answer both of these.
#         (a) Why -inf before the softmax rather than zeroing the weights after it?
#             What would the rows sum to if you zeroed them afterwards?
#         (b) The scores are divided by sqrt(D). Try it without: print the largest weight
#             in a row for D = 16 and for D = 256, with and without the division. What
#             happens to the softmax as D grows, and what does that do to the gradient?
