# USAGE
# python3 02_bottleneck_and_attention.py
# python3 02_bottleneck_and_attention.py --lengths 10 20 40
#
# The bottleneck, made to bite, and then removed. One architecture, one extra line, and
# the difference measured at three input lengths.

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("-l", "--lengths", type=int, nargs="+", default=[10, 20, 30])
ap.add_argument("-s", "--steps", type=int, default=1500)
ap.add_argument("--hidden", type=int, default=64)
args = vars(ap.parse_args())

VOCAB = 12                                   # digits 0-9, plus <s> at 10
START_ID, HID = 10, args["hidden"]


class Seq2Seq(nn.Module):
    """The same encoder-decoder, with attention as a switch rather than a rewrite."""

    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.es = nn.Embedding(VOCAB, 32)
        self.enc = nn.GRU(32, HID, batch_first=True)
        self.et = nn.Embedding(VOCAB, 32)
        self.dec = nn.GRU(32 + HID, HID, batch_first=True)
        self.out = nn.Linear(HID * 2 if attention else HID, VOCAB)

    def forward(self, x, y_in):
        enc_out, hn = self.enc(self.es(x))            # enc_out: one vector per input position
        ctx = hn[-1].unsqueeze(1).expand(-1, y_in.size(1), -1)
        dec_out, _ = self.dec(torch.cat([self.et(y_in), ctx], -1), hn)
        if not self.attention:
            return self.out(dec_out), None            # the last encoder state is all there is
        # dot-product attention: score every output position against every input position
        scores = dec_out @ enc_out.transpose(1, 2) / math.sqrt(enc_out.size(-1))
        weights = torch.softmax(scores, -1)
        return self.out(torch.cat([dec_out, weights @ enc_out], -1)), weights


def train_and_score(length, attention):
    """Task: read a string of digits, write the same string back."""
    torch.manual_seed(0)
    model = Seq2Seq(attention)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    start = torch.full((64, 1), START_ID)
    for _ in range(args["steps"]):
        x = torch.randint(0, 10, (64, length))
        y_in = torch.cat([start, x[:, :-1]], 1)
        logits, _ = model(x, y_in)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), x.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    g = torch.Generator().manual_seed(3)              # the same test set for both models
    x = torch.randint(0, 10, (300, length), generator=g)
    with torch.no_grad():
        y = torch.full((300, 1), START_ID)
        for _ in range(length):
            y = torch.cat([y, model(x, y)[0][:, -1].argmax(-1, keepdim=True)], 1)
        pred = y[:, 1:]
    return (float((pred == x).all(1).float().mean()),
            float((pred == x).float().mean()), model)


print("copy a string of digits, %s training steps, one context vector of %d numbers\n"
      % ("{:,}".format(args["steps"]), HID))
print("%-10s %22s %22s" % ("", "no attention", "with attention"))
print("%-10s %11s %10s %11s %10s" % ("length", "exact", "per char", "exact", "per char"))
results = {}
for length in args["lengths"]:
    t0 = time.perf_counter()
    plain = train_and_score(length, False)
    withatt = train_and_score(length, True)
    results[length] = (plain[0], withatt[0])
    print("%-10d %10.1f%% %9.1f%% %10.1f%% %9.1f%%   (%.0f s)"
          % (length, 100 * plain[0], 100 * plain[1], 100 * withatt[0], 100 * withatt[1],
             time.perf_counter() - t0))
    model = withatt[2]

longest = max(args["lengths"])
plain_end, att_end = results[longest]
assert att_end > plain_end, "attention should help at length %d" % longest

# ------------------- What the decoder is looking at -------------------
torch.manual_seed(1)
x = torch.randint(0, 10, (1, longest))
with torch.no_grad():
    y = torch.full((1, 1), START_ID)
    for _ in range(longest):
        y = torch.cat([y, model(x, y)[0][:, -1].argmax(-1, keepdim=True)], 1)
    _, weights = model(x, y[:, :-1])
att = weights[0]

print("\nwhere each output position looked, at length %d (column = input position)" % longest)
print("       " + "".join("%-3d" % j for j in range(longest)))
for i in range(min(longest, 12)):
    row = "".join(" # " if float(att[i, j]) > 0.5 else (" + " if float(att[i, j]) > 0.15 else " . ")
                  for j in range(longest))
    print("out %-3d%s  %d" % (i, row, int(x[0, i])))
peak = float(att.max(-1).values.mean())
diag = float(att.argmax(-1).float().sub(torch.arange(att.size(0)).float()).abs().mean())

print("\nThe diagonal is not in the code. Nobody said 'output position i corresponds to input")
print("position i' - the model found it because it is the only way to score well.")
print("Average weight on the chosen position: %.2f. Average distance from the diagonal: %.2f."
      % (peak, diag))

print("\nWithout attention, the decoder starts writing with %d numbers and nothing else." % HID)
print("At length %d that lost it %.0f points of exact match. With attention it re-reads the"
      % (longest, 100 * (att_end - plain_end)))
print("input at every step, and the length stops mattering.")
print("\nThe cost is one score per output-input pair: %d x %d = %s scores for this example,"
      % (longest, longest, "{:,}".format(longest * longest)))
print("and that quadratic is the price the transformer pays too.")
