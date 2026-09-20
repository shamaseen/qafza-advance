# USAGE
# python3 solutions/task1_multihead_by_hand.py
#
# NLP chapter 6, task 1 - the worked answer.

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
    Wq, Wk, Wv = mha.in_proj_weight.chunk(3, 0)
    Wo = mha.out_proj.weight

# ------------------- 1. Project, split, attend, join -------------------
with torch.no_grad():
    q, k, v = x @ Wq.T, x @ Wk.T, x @ Wv.T                       # a. project
    q, k, v = (t.view(1, T, H, DH).transpose(1, 2) for t in (q, k, v))   # b. split
    weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(DH), -1)  # c. attend
    joined = (weights @ v).transpose(1, 2).reshape(1, T, D)      # d. join
    mine = joined @ Wo.T

# ------------------- 2. The checks -------------------
gap = float((mine - reference).abs().max())
print("max difference from nn.MultiheadAttention: %.2e" % gap)
assert gap < 1e-5, "your output and torch's do not agree"
assert weights.shape == (1, H, T, T), "the weights should be one T x T matrix per head"
assert float((weights.sum(-1) - 1).abs().max()) < 1e-6, "each row must sum to 1"
assert float((weights - ref_weights).abs().max()) < 1e-5, "the weights disagree too"
print("output, shape and weights all match, %d heads of %d" % (H, DH))

# ------------------- 3. What the heads cost -------------------
print("\n%-8s %14s %10s" % ("heads", "parameters", "per head"))
for h in (1, 2, 4, 8):
    layer = nn.MultiheadAttention(D, h, bias=False)
    n = sum(p.numel() for p in layer.parameters())
    print("%-8d %14s %10d" % (h, "{:,}".format(n), D // h))

# TODO 2, answered:
# The count is the same for every H: four D x D matrices (q, k, v and the output
# projection). The heads are a *view* of those same weights - the width D is split into H
# slices of D/H, not duplicated. What changes is what the layer can represent: one head
# computes a single distribution over positions and mixes the values by it, so every
# dimension of the output is mixed the same way. Four heads compute four distributions and
# apply each to its own quarter of the width, so the layer can attend to the subject and
# to the punctuation at the same time. The cost of that is resolution: each head now
# scores with vectors of 4 numbers instead of 16.

# ------------------- Which position does each head prefer? -------------------
print("\nhead 0, the position each row attends to most (untrained, so this means nothing)")
head0 = weights[0, 0]
for i in range(T):
    print("  position %d -> position %d (weight %.2f)"
          % (i, int(head0[i].argmax()), float(head0[i].max())))

# TODO 3, answered:
# In a trained model the patterns are readable: a head that attends to the previous token,
# a head that attends to the next one, a head that points at the verb of the sentence, a
# head that follows coreference. Chapter 6's bert_heads figure shows the most common one
# of all - a head that spends most of its weight on [CLS] and [SEP]. That is a head with
# nothing to contribute for this input parking its attention on a token that carries no
# content, which is worth remembering the next time an attention map is offered as an
# explanation of what a model did.
