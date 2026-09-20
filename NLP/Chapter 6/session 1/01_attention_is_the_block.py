# USAGE
# python3 01_attention_is_the_block.py
# python3 01_attention_is_the_block.py --heads 8 --width 64
#
# A transformer block, built from nn.Linear and nothing else, then checked against
# torch's own nn.TransformerEncoderLayer piece by piece.

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("-d", "--width", type=int, default=32)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("-n", "--length", type=int, default=6)
args = vars(ap.parse_args())

torch.manual_seed(0)
D, H, T = args["width"], args["heads"], args["length"]
assert D % H == 0, "the width has to divide evenly into heads"
DH = D // H

# ------------------- Multi-head attention, by hand -------------------
mha = nn.MultiheadAttention(D, H, batch_first=True, bias=False)
x = torch.randn(1, T, D)

with torch.no_grad():
    ref_out, ref_w = mha(x, x, x, need_weights=True, average_attn_weights=False)

    Wq, Wk, Wv = mha.in_proj_weight.chunk(3, 0)     # torch packs all three into one matrix
    q, k, v = x @ Wq.T, x @ Wk.T, x @ Wv.T
    # (1, T, D) -> (1, heads, T, D/heads): each head gets its own slice of the width
    q, k, v = (t.view(1, T, H, DH).transpose(1, 2) for t in (q, k, v))
    weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(DH), -1)
    heads_out = (weights @ v).transpose(1, 2).reshape(1, T, D)
    hand_out = heads_out @ mha.out_proj.weight.T

print("width %d, %d heads of %d" % (D, H, DH))
print("attention weights: %s per head, %d heads" % (tuple(weights.shape[-2:]), H))
gap = float((hand_out - ref_out).abs().max())
print("max difference from nn.MultiheadAttention: %.2e" % gap)
assert gap < 1e-5, "the hand version and torch's disagree"
assert float((weights - ref_w).abs().max()) < 1e-5, "the weight matrices disagree too"

# ------------------- What one head costs -------------------
one_head = nn.MultiheadAttention(D, 1, batch_first=True, bias=False)
print("\nparameters: %d heads %s, 1 head %s - the same, because the width is split, not copied"
      % (H, "{:,}".format(sum(p.numel() for p in mha.parameters())),
         "{:,}".format(sum(p.numel() for p in one_head.parameters()))))

# ------------------- The whole block -------------------
FF = 4 * D                                          # the usual ratio, and the usual surprise
layer = nn.TransformerEncoderLayer(D, H, FF, batch_first=True, norm_first=True)
att_p = sum(p.numel() for n, p in layer.named_parameters() if "self_attn" in n)
mlp_p = sum(p.numel() for n, p in layer.named_parameters() if n.startswith("linear"))
norm_p = sum(p.numel() for n, p in layer.named_parameters() if "norm" in n)
total = sum(p.numel() for p in layer.parameters())
assert att_p + mlp_p + norm_p == total

print("\none encoder layer, width %d, feed-forward %d" % (D, FF))
for name, n in (("attention", att_p), ("feed-forward", mlp_p), ("layer norms", norm_p)):
    print("  %-14s %8s  %5.1f%%" % (name, "{:,}".format(n), 100 * n / total))
print("  %-14s %8s" % ("total", "{:,}".format(total)))

# ------------------- The residual, which is chapter 5's fix again -------------------
def gradient_through(depth, residual):
    """The same weights both times. The only difference is the `h +`."""
    torch.manual_seed(1)
    layers = [nn.Linear(D, D) for _ in range(depth)]
    x_in = torch.randn(1, T, D, requires_grad=True)
    h = x_in
    for layer_ in layers:
        f_ = torch.tanh(layer_(h))
        h = h + f_ if residual else f_
    h.sum().backward()
    return float(x_in.grad.norm())


print("\ngradient norm reaching the input, same weights both ways")
print("%-8s %14s %14s %10s" % ("depth", "with residual", "without", "ratio"))
for depth in (4, 8, 16, 32):
    on = gradient_through(depth, True)
    off = gradient_through(depth, False)
    print("%-8d %14.3e %14.3e %10.0f" % (depth, on, off, on / off))
assert gradient_through(32, True) > gradient_through(32, False), \
    "the residual path should carry more gradient"

print("\nx + f(x) is the same idea as the LSTM's c = f * c + i * g: a path from the loss to")
print("the input with no weight matrix on it. That is what makes a 96-layer stack trainable,")
print("and it is why every block in every transformer has those two additions in it.")
