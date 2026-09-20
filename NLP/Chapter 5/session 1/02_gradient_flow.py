# USAGE
# python3 02_gradient_flow.py
# python3 02_gradient_flow.py --length 60
#
# How far back a gradient actually reaches. One real backward pass per architecture, and
# the answer measured at every input position rather than argued about.

import argparse

import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("-n", "--length", type=int, default=40)
ap.add_argument("--hidden", type=int, default=32)
args = vars(ap.parse_args())

torch.manual_seed(0)
T, HID, IN = args["length"], args["hidden"], 16


def reach(module, forget_bias=None):
    """Gradient of the last hidden state with respect to each input position."""
    if forget_bias is not None:                       # torch leaves every LSTM bias at 0
        with torch.no_grad():                         # bias layout is i, f, g, o
            module.bias_ih_l0[HID:2 * HID].fill_(forget_bias)
    x = torch.randn(1, T, IN, requires_grad=True)
    out, _ = module(x)
    out[:, -1].sum().backward()                       # one scalar, one backward pass
    return x.grad[0].norm(dim=1)                      # one number per position


runs = {
    "RNN": reach(nn.RNN(IN, HID, batch_first=True)),
    "LSTM, forget bias 0": reach(nn.LSTM(IN, HID, batch_first=True)),
    "LSTM, forget bias 3": reach(nn.LSTM(IN, HID, batch_first=True), forget_bias=3.0),
}

print("gradient norm arriving at each input position (the last position is %d)\n" % (T - 1))
print("%-22s %10s %10s %10s %12s" % ("", "at t=%d" % (T - 1), "at t=%d" % (T // 2), "at t=0", "ratio"))
for name, g in runs.items():
    last, mid, first = float(g[-1]), float(g[T // 2]), float(g[0])
    print("%-22s %10.2e %10.2e %10.2e %12.1e" % (name, last, mid, first, first / last))

# ------------------- what the numbers say -------------------
rnn_ratio = float(runs["RNN"][0] / runs["RNN"][-1])
open_ratio = float(runs["LSTM, forget bias 3"][0] / runs["LSTM, forget bias 3"][-1])
print("\nThe plain RNN's first position gets %.0e of what the last one gets." % rnn_ratio)
print("With the forget gate opened it is %.0e - %.0e times more signal at the same distance."
      % (open_ratio, open_ratio / rnn_ratio if rnn_ratio else float("inf")))
assert open_ratio > rnn_ratio, "opening the forget gate should carry the gradient further"

print("\nNothing here was trained. This is the architecture before any learning, and it")
print("already decides how far back learning can reach. Clipping bounds the explosion;")
print("only the gate does anything about the decay.")
