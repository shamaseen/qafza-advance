# USAGE
# python3 task1_multihead_by_hand.py
#
# NLP chapter 6, task 1 - multi-head attention from the definition
# Fill in the TODOs. The worked answer is in solutions/task1_multihead_by_hand.py.

import math

import torch
import torch.nn as nn

torch.manual_seed(0)
T, D, H = 6, 16, 4
DH = D // H
mha = nn.MultiheadAttention(D, H, batch_first=True, bias=False)
x = torch.randn(1, T, D)

with torch.no_grad():
    reference, ref_weights = mha(x, x, x, need_weights=True, average_attn_weights=False)
    Wq, Wk, Wv = mha.in_proj_weight.chunk(3, 0)     # torch packs q, k and v into one matrix
    Wo = mha.out_proj.weight

# ------------------- 1. Project, split, attend, join -------------------
# TODO 1: work out the same output yourself, inside `with torch.no_grad():`.
#         a. project:  q = x @ Wq.T, and the same for k and v
#         b. split:    (1, T, D) -> (1, H, T, DH) with .view(1, T, H, DH).transpose(1, 2)
#         c. attend:   softmax(q @ k.transpose(-2, -1) / sqrt(DH)) @ v, per head
#         d. join:     .transpose(1, 2).reshape(1, T, D), then @ Wo.T
#         Keep the attention weights from step c as well - the checks want them.
weights = None
mine = None

# ------------------- 2. The checks -------------------
if mine is None:
    print("fill in TODO 1 above and these checks will run")
else:
    gap = float((mine - reference).abs().max())
    print("max difference from nn.MultiheadAttention: %.2e" % gap)
    assert gap < 1e-5, "your output and torch's do not agree"

    assert weights.shape == (1, H, T, T), "the weights should be one T x T matrix per head"
    assert float((weights.sum(-1) - 1).abs().max()) < 1e-6, "each row must sum to 1"
    assert float((weights - ref_weights).abs().max()) < 1e-5, "the weights disagree too"
    print("output, shape and weights all match, %d heads of %d" % (H, DH))

# ------------------- 3. What the heads cost -------------------
# TODO 2: count the parameters of nn.MultiheadAttention(D, H) for H = 1, 2, 4, 8, bias=False.
#         Print them. Explain in a comment why the number does not change, and what does
#         change - what is different about what the layer can represent.

# TODO 3: take the weights of one head and print, for each position, which position it
#         attends to most. These are untrained random weights, so the pattern means nothing.
#         Say in a comment what you would expect to see instead in a trained model's head,
#         and name one pattern from chapter 6's bert_heads figure.
