# USAGE
# python3 task1_rnn_cell_by_hand.py
#
# NLP chapter 5, task 1 - a recurrent cell from the definition
# Fill in the TODOs. The worked answer is in solutions/task1_rnn_cell_by_hand.py.

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
IN, HID, STEPS = 4, 5, 7
cell = nn.RNNCell(IN, HID)
xs = torch.randn(STEPS, 1, IN)

# torch's reference run, one step at a time
h = torch.zeros(1, HID)
reference = []
with torch.no_grad():
    for t in range(STEPS):
        h = cell(xs[t], h)
        reference.append(h.numpy().copy())

# the same weights, as plain numpy arrays. nn.RNNCell stores them transposed.
Wx = cell.weight_ih.detach().numpy().T      # (IN, HID)
Wh = cell.weight_hh.detach().numpy().T      # (HID, HID)
bx = cell.bias_ih.detach().numpy()
bh = cell.bias_hh.detach().numpy()
X = xs.numpy()[:, 0, :]                     # (STEPS, IN)

# ------------------- 1. The forward pass -------------------
# TODO 1: run the recurrence yourself. Start from a hidden state of zeros and, at each
#         step, compute h = tanh(x @ Wx + h @ Wh + bx + bh). Collect one h per step.
mine = []

# ------------------- 2. The check -------------------
if not mine:
    print("fill in TODO 1 above and this check will run")
else:
    gap = max(float(np.abs(a - b).max()) for a, b in zip(mine, reference))
    print("max difference from nn.RNNCell: %.2e" % gap)
    assert gap < 1e-6, "your cell and torch's do not agree"
    print("identical to torch, %d steps" % STEPS)

# ------------------- 3. How far back does it reach? -------------------
# TODO 2: the same cell, but now measure the gradient. Make an input tensor with
#         requires_grad=True, run it through nn.RNN(IN, HID, batch_first=True), call
#         .backward() on the sum of the last hidden state, and print the norm of the
#         gradient at the first and the last input position.
#         Then do the same for nn.LSTM with its forget-gate bias set to 3.0
#         (module.bias_ih_l0[HID:2 * HID].fill_(3.0), inside torch.no_grad()).
#         Which architecture still has signal at position 0, and by what factor?

# TODO 3: in a comment, answer this: the parameter count of this cell does not depend on
#         the length of the sequence. What does grow with the sequence length, and why is
#         that the thing that limits what an RNN can learn?
