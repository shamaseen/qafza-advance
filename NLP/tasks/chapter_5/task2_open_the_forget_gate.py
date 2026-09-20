# USAGE
# python3 task2_open_the_forget_gate.py
#
# NLP chapter 5, task 2 - make an LSTM remember
# An LSTM with torch's default initialisation cannot do this task. One line fixes it.
# Fill in the TODOs. The worked answer is in solutions/task2_open_the_forget_gate.py.
#
# Takes well under a minute: it trains two small models.

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, LAG, HID, STEPS = 6, 25, 64, 2000        # symbols 1..5, so chance is 20%


def batch(n, g=None):
    """Remember the first symbol, answer it LAG distractors later."""
    x = torch.randint(1, VOCAB, (n, LAG + 1), generator=g)
    return x, x[:, 0].clone()


class Recall(nn.Module):
    def __init__(self, forget_bias=None):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 16)
        self.lstm = nn.LSTM(16, HID, batch_first=True)
        # TODO 1: if forget_bias is not None, set the forget gate's bias to it.
        #         torch stores one bias vector of 4 * HID, in the order i, f, g, o, so the
        #         forget slice is self.lstm.bias_ih_l0[HID:2 * HID]. Fill it, inside a
        #         `with torch.no_grad():` block, because this is initialisation, not training.
        self.out = nn.Linear(HID, VOCAB)

    def forward(self, x):
        o, _ = self.lstm(self.emb(x))
        return self.out(o[:, -1])               # only the final state is asked anything


def train(forget_bias):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(7)
    x_eval, y_eval = batch(500, g=g)            # the same held-out set for both models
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

# TODO 2: train a second model with forget_bias=3.0 and print its score the same way.
opened = None

# ------------------- The check -------------------
if opened is None:
    print("fill in the TODOs above and this check will run")
else:
    print("\nchance is %.0f%%, and 0.5 ** %d is %.0e of the cell left"
          % (100 / (VOCAB - 1), LAG, 0.5 ** LAG))
    assert opened > 0.9, "the opened gate should solve this task, not approach it"
    assert opened > default + 0.3, "the default should be far behind"
    print("the open gate solved it and the default did not")

# TODO 3: in a comment, answer this: nothing about the LSTM's *architecture* changed
#         between the two runs. Why does a number chosen before training decide whether
#         the model can learn at all? What does sigmoid(0) ** 25 have to do with it?
