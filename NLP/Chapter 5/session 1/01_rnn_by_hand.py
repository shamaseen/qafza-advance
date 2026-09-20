# USAGE
# python3 01_rnn_by_hand.py
# python3 01_rnn_by_hand.py -t "the food was not good"
#
# A recurrent step is three lines of arithmetic. Here they are in numpy, run over a real
# sentence, and checked against torch's own cell.

import argparse

import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("-t", "--text", default="the food was good and not expensive")
ap.add_argument("--hidden", type=int, default=6)
args = vars(ap.parse_args())

torch.manual_seed(0)
words = args["text"].split()
vocab = sorted(set(words))
IN, HID = 5, args["hidden"]

emb = nn.Embedding(len(vocab), IN)
cell = nn.RNNCell(IN, HID)
ids = torch.tensor([vocab.index(w) for w in words])
xs = emb(ids).detach()

# ------------------- torch, one step at a time -------------------
h = torch.zeros(1, HID)
hs_torch = []
with torch.no_grad():
    for t in range(len(words)):
        h = cell(xs[t:t + 1], h)
        hs_torch.append(h.clone())

# ------------------- the same thing, by hand -------------------
# nn.RNNCell stores its weights transposed, hence the .T
Wx = cell.weight_ih.detach().numpy().T
Wh = cell.weight_hh.detach().numpy().T
b = cell.bias_ih.detach().numpy() + cell.bias_hh.detach().numpy()
X = xs.numpy()

h = np.zeros(HID)
hs_hand = []
for t, word in enumerate(words):
    h = np.tanh(X[t] @ Wx + h @ Wh + b)          # the whole of a recurrent network
    hs_hand.append(h.copy())
    print("%-12s h = %s" % (word, " ".join("%+.2f" % v for v in h)))

# ------------------- the check -------------------
gap = max(float(np.abs(a - b_.numpy()).max()) for a, b_ in zip(hs_hand, hs_torch))
print("\nmax difference from nn.RNNCell: %.2e" % gap)
assert gap < 1e-6, "the hand cell and torch's disagree"

# ------------------- what is actually shared -------------------
print("\nparameters: W_x %s, W_h %s, b %s = %d numbers, reused at every position"
      % (Wx.shape, Wh.shape, b.shape, Wx.size + Wh.size + b.size))
print("A sentence twice as long does not add a single parameter. It adds a loop iteration,")
print("and one more matrix the gradient has to travel back through - which is the next script.")
