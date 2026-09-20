# USAGE
# python3 solutions/task2_open_the_forget_gate.py
#
# NLP chapter 5, task 2 - the worked answer.

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, LAG, HID, STEPS = 6, 25, 64, 2000


def batch(n, g=None):
    x = torch.randint(1, VOCAB, (n, LAG + 1), generator=g)
    return x, x[:, 0].clone()


class Recall(nn.Module):
    def __init__(self, forget_bias=None):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 16)
        self.lstm = nn.LSTM(16, HID, batch_first=True)
        if forget_bias is not None:
            with torch.no_grad():                       # initialisation, not training
                self.lstm.bias_ih_l0[HID:2 * HID].fill_(forget_bias)
        self.out = nn.Linear(HID, VOCAB)

    def forward(self, x):
        o, _ = self.lstm(self.emb(x))
        return self.out(o[:, -1])


def train(forget_bias):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(7)
    x_eval, y_eval = batch(500, g=g)
    m = Recall(forget_bias)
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


t0 = time.perf_counter()
default = train(None)
print("forget bias 0 (torch default): %.1f%%   (%.0f s)" % (100 * default, time.perf_counter() - t0))

t0 = time.perf_counter()
opened = train(3.0)
print("forget bias 3:                 %.1f%%   (%.0f s)" % (100 * opened, time.perf_counter() - t0))

# ------------------- The check -------------------
print("\nchance is %.0f%%, and 0.5 ** %d is %.0e of the cell left"
      % (100 / (VOCAB - 1), LAG, 0.5 ** LAG))
assert opened > 0.9, "the opened gate should solve this task, not approach it"
assert opened > default + 0.3, "the default should be far behind"
print("the open gate solved it and the default did not")

print("\nkept per step:  sigmoid(0) = %.2f   sigmoid(3) = %.2f"
      % (torch.sigmoid(torch.tensor(0.0)), torch.sigmoid(torch.tensor(3.0))))
print("kept after %d:   %.0e              %.2f"
      % (LAG, 0.5 ** LAG, float(torch.sigmoid(torch.tensor(3.0))) ** LAG))

# TODO 3, answered:
# The forget gate is sigmoid(something + bias), and before training the "something" is
# small random numbers, so the gate is whatever the bias says. At bias 0 the gate sits at
# 0.5: the cell is multiplied by about 0.5 at every step, and sigmoid(0) ** 25 is 3e-08.
# The first symbol is gone long before the question is asked, and it is gone on the
# backward pass too - there is no gradient telling the gate to open, because there is no
# surviving signal for it to improve. At bias 3 the gate starts at 0.95, 0.95 ** 25 is
# 0.28, the answer survives to the end, and gradient descent has something to work with.
# The architecture was capable both times. Only one of the two could get started.
