# USAGE
# python3 02_positions.py
#
# Attention has no idea what order the words came in. Three ways to tell it, and the
# measurement that proves it did not know.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
T, D = 8, 32
x = torch.randn(1, T, D)
perm = torch.randperm(T)
print("positions shuffled to:", perm.tolist())


def unshuffle_test(inp_fn):
    """Run attention on the input and on a shuffled input, then undo the shuffle."""
    with torch.no_grad():
        a = F.scaled_dot_product_attention(*(3 * [inp_fn(torch.arange(T))]))
        b = F.scaled_dot_product_attention(*(3 * [inp_fn(perm)]))
    return float((a[:, perm] - b).abs().max())


# ------------------- 1. No positional information at all -------------------
plain = unshuffle_test(lambda idx: x[:, idx])
print("\nattention alone, difference after unshuffling: %.2e" % plain)
assert plain < 1e-5, "attention with no positions is permutation equivariant"
print("zero. The output moved with the words, which means the words were the only input.")

# ------------------- 2. Sinusoidal positions, as in the original paper -------------------
def sinusoid(n, d):
    pos = torch.arange(n).unsqueeze(1).float()
    i = torch.arange(0, d, 2).float()
    ang = pos / torch.pow(10000, i / d)
    out = torch.zeros(n, d)
    out[:, 0::2] = torch.sin(ang)
    out[:, 1::2] = torch.cos(ang)
    return out


PE = sinusoid(T, D)
sinus = unshuffle_test(lambda idx: x[:, idx] + PE)
print("\nsinusoidal positions added: %.2e - a different answer, so order is now visible" % sinus)
assert sinus > 0.1

print("\nwhy sinusoids: the dot product between two positions depends on their distance")
for gap in (1, 2, 4, 7):
    sims = [float(F.cosine_similarity(PE[i], PE[i + gap], dim=0)) for i in range(T - gap)]
    print("  %d apart: cosine %.3f (averaged over %d pair%s)"
          % (gap, sum(sims) / len(sims), len(sims), "" if len(sims) == 1 else "s"))
print("Nearby positions look alike and distant ones do not, without anyone training it.")

# ------------------- 3. Learned positions, which is what BERT actually uses -------------------
learned = nn.Embedding(512, D)
learn_test = unshuffle_test(lambda idx: x[:, idx] + learned(torch.arange(T)))
print("\nlearned position embeddings: %.2e" % learn_test)
print("one vector per position, trained with everything else. Simpler, and it is what BERT,")
print("RoBERTa and AraBERT all do - at the cost of a hard maximum length (%d here)." % 512)

# ------------------- 4. What each one costs -------------------
print("\n%-28s %14s %22s" % ("scheme", "parameters", "longer than training?"))
print("%-28s %14s %22s" % ("sinusoidal", "0", "works, untrained"))
print("%-28s %14s %22s" % ("learned absolute", "{:,}".format(512 * D), "breaks at the limit"))
print("%-28s %14s %22s" % ("rotary / relative", "0", "extrapolates better"))
print("\nRotary embeddings, which most recent models use, rotate q and k by an angle that")
print("depends on the position, so the score between two positions depends on their")
print("difference rather than their absolute index. Same idea as the sinusoids, applied")
print("inside the attention instead of at the input.")
