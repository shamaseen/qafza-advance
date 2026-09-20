# USAGE
# python3 02_forget_bias.py
# python3 02_forget_bias.py --lag 40 --steps 4000
#
# One task, four models, and the surprise: an LSTM with torch's default forget bias loses
# to a plain RNN. One line of initialisation turns it around.

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("-l", "--lag", type=int, default=25, help="distractors between the symbol and the question")
ap.add_argument("-s", "--steps", type=int, default=2500)
ap.add_argument("--hidden", type=int, default=64)
args = vars(ap.parse_args())

VOCAB = 6                                    # symbols 1..5, so chance is 20%
LAG, STEPS, HID = args["lag"], args["steps"], args["hidden"]


def batch(n, g=None):
    """Remember the first symbol, answer it LAG steps later."""
    x = torch.randint(1, VOCAB, (n, LAG + 1), generator=g)
    return x, x[:, 0].clone()


class Recall(nn.Module):
    def __init__(self, kind, forget_bias=None):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 16)
        self.rnn = (nn.RNN(16, HID, batch_first=True) if kind == "RNN"
                    else nn.LSTM(16, HID, batch_first=True))
        if forget_bias is not None:
            with torch.no_grad():                    # bias layout is i, f, g, o
                self.rnn.bias_ih_l0[HID:2 * HID].fill_(forget_bias)
        self.out = nn.Linear(HID, VOCAB)

    def forward(self, x):
        o, _ = self.rnn(self.emb(x))
        return self.out(o[:, -1])                    # only the last state is asked anything


def train(kind, forget_bias=None, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(7)
    x_eval, y_eval = batch(500, g=g)                 # the same held-out set for every model
    m = Recall(kind, forget_bias)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(STEPS):
        x, y = batch(64)
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        return float((m(x_eval).argmax(1) == y_eval).float().mean())


MODELS = [("plain RNN", "RNN", None),
          ("LSTM, forget bias 0 (torch default)", "LSTM", None),
          ("LSTM, forget bias 3", "LSTM", 3.0)]

print("remember one symbol across %d distractors, %s training steps, chance %.0f%%\n"
      % (LAG, "{:,}".format(STEPS), 100 / (VOCAB - 1)))
scores = {}
for label, kind, fb in MODELS:
    t0 = time.perf_counter()
    scores[label] = train(kind, fb)
    print("%-38s %5.1f%%   (%.0f s)" % (label, 100 * scores[label], time.perf_counter() - t0))

# ------------------- Why the default loses -------------------
open_gate = float(torch.sigmoid(torch.tensor(3.0)))
print("\nforget gate at bias 0: sigmoid(0) = 0.50, so %d steps later %.0e of the cell is left"
      % (LAG, 0.5 ** LAG))
print("forget gate at bias 3: sigmoid(3) = %.2f, so %d steps later %.2f of it is left"
      % (open_gate, LAG, open_gate ** LAG))
assert scores["LSTM, forget bias 3"] > scores["LSTM, forget bias 0 (torch default)"], \
    "opening the forget gate should help on this task"

print("\nThe gate is not the idea. The gate being open at the start is the idea: until the")
print("model has learned anything, the forget gate is whatever its bias says, and a gate")
print("sitting at 0.5 is a cell with a half-life of one step.")
print("\nTry --lag 40, and add (\"LSTM, forget bias 1\", \"LSTM\", 1.0) to MODELS: bias 1 is")
print("enough at 25 distractors and not at 40, because 0.73 ** 40 is already 3e-06.")
