# USAGE
# python3 solutions/task1_rnn_cell_by_hand.py
#
# NLP chapter 5, task 1 - the worked answer.

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
IN, HID, STEPS = 4, 5, 7
cell = nn.RNNCell(IN, HID)
xs = torch.randn(STEPS, 1, IN)

h = torch.zeros(1, HID)
reference = []
with torch.no_grad():
    for t in range(STEPS):
        h = cell(xs[t], h)
        reference.append(h.numpy().copy())

Wx = cell.weight_ih.detach().numpy().T
Wh = cell.weight_hh.detach().numpy().T
bx = cell.bias_ih.detach().numpy()
bh = cell.bias_hh.detach().numpy()
X = xs.numpy()[:, 0, :]

# ------------------- 1. The forward pass -------------------
h = np.zeros(HID)
mine = []
for t in range(STEPS):
    h = np.tanh(X[t] @ Wx + h @ Wh + bx + bh)      # the whole recurrence, one line
    mine.append(h.reshape(1, HID).copy())

# ------------------- 2. The check -------------------
gap = max(float(np.abs(a - b).max()) for a, b in zip(mine, reference))
print("max difference from nn.RNNCell: %.2e" % gap)
assert gap < 1e-6, "your cell and torch's do not agree"
print("identical to torch, %d steps" % STEPS)

# ------------------- 3. How far back does it reach? -------------------
T = 40


def reach(module, forget_bias=None):
    if forget_bias is not None:
        with torch.no_grad():                      # bias layout is i, f, g, o
            module.bias_ih_l0[HID:2 * HID].fill_(forget_bias)
    x = torch.randn(1, T, IN, requires_grad=True)
    out, _ = module(x)
    out[:, -1].sum().backward()
    g = x.grad[0].norm(dim=1)
    return float(g[0]), float(g[-1])


torch.manual_seed(0)
rnn_first, rnn_last = reach(nn.RNN(IN, HID, batch_first=True))
lstm_first, lstm_last = reach(nn.LSTM(IN, HID, batch_first=True), forget_bias=3.0)

print("\ngradient reaching position 0 over %d steps" % T)
print("  RNN               first %.2e   last %.2e   ratio %.1e"
      % (rnn_first, rnn_last, rnn_first / rnn_last))
print("  LSTM, forget b=3  first %.2e   last %.2e   ratio %.1e"
      % (lstm_first, lstm_last, lstm_first / lstm_last))
print("the LSTM carries %.0e times more signal to position 0"
      % ((lstm_first / lstm_last) / (rnn_first / rnn_last)))
assert lstm_first / lstm_last > rnn_first / rnn_last, "the gated cell should reach further back"

# TODO 3, answered:
# What grows with the sequence length is the number of times the *same* matrix W_h is
# applied between the loss and an early input. The gradient arriving at step 0 carries a
# factor of roughly (largest eigenvalue of W_h) ** T. Below 1 that vanishes, above 1 it
# explodes, and the parameters cannot both be stable to train and able to carry signal a
# hundred steps. Gating does not remove the matrix - it adds a second path, c = f * c + i * g,
# on which nothing is multiplied by a weight matrix at all, so the gradient can travel that
# path instead.
