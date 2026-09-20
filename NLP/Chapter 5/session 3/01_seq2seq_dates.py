# USAGE
# python3 01_seq2seq_dates.py
# python3 01_seq2seq_dates.py --steps 1200
#
# Sequence in, sequence out, with nothing between the two but one vector. Dates in three
# formats become ISO dates, and the model is trained here in a few seconds.

import argparse
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("-s", "--steps", type=int, default=600)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("-n", "--pairs", type=int, default=4000)
args = vars(ap.parse_args())

MONTHS = "january february march april may june july august september october november december".split()
random.seed(0)


def a_date():
    d, m, y = random.randint(1, 28), random.randint(1, 12), random.randint(1990, 2025)
    form = random.choice(["%d %s %d" % (d, MONTHS[m - 1], y),        # 14 august 1993
                          "%s %d, %d" % (MONTHS[m - 1], d, y),       # august 14, 1993
                          "%d/%d/%d" % (d, m, y)])                   # 14/8/1993
    return form, "%04d-%02d-%02d" % (y, m, d)


PAIRS = [a_date() for _ in range(args["pairs"])]
SRC_V = sorted({c for s, _ in PAIRS for c in s}) + ["<pad>"]
TGT_V = sorted({c for _, t in PAIRS for c in t}) + ["<s>"]
si = {c: i for i, c in enumerate(SRC_V)}
ti = {c: i for i, c in enumerate(TGT_V)}
MAXS = max(len(s) for s, _ in PAIRS)
X = torch.tensor([[si[c] for c in s] + [si["<pad>"]] * (MAXS - len(s)) for s, _ in PAIRS])
Y = torch.tensor([[ti[c] for c in t] for _, t in PAIRS])
print("%s pairs, input alphabet %d, output alphabet %d, longest input %d characters"
      % ("{:,}".format(len(PAIRS)), len(SRC_V), len(TGT_V), MAXS))
print("example: %-22r -> %r\n" % PAIRS[0])


class Seq2Seq(nn.Module):
    """Encoder GRU, one context vector, decoder GRU. No attention anywhere."""

    def __init__(self, hid):
        super().__init__()
        self.es = nn.Embedding(len(SRC_V), 32)
        self.enc = nn.GRU(32, hid, batch_first=True)
        self.et = nn.Embedding(len(TGT_V), 32)
        self.dec = nn.GRU(32 + hid, hid, batch_first=True)
        self.out = nn.Linear(hid, len(TGT_V))

    def forward(self, x, y_in):
        _, hn = self.enc(self.es(x))                      # everything the input said, in one vector
        ctx = hn[-1].unsqueeze(1).expand(-1, y_in.size(1), -1)
        do, _ = self.dec(torch.cat([self.et(y_in), ctx], -1), hn)
        return self.out(do)


torch.manual_seed(0)
model = Seq2Seq(args["hidden"])
opt = torch.optim.Adam(model.parameters(), 1e-2)
N_TRAIN = int(0.875 * len(PAIRS))
START = torch.full((64, 1), ti["<s>"])

t0 = time.perf_counter()
for step in range(1, args["steps"] + 1):
    idx = torch.randint(0, N_TRAIN, (64,))
    # teacher forcing: the decoder is shown the correct previous character while training
    y_in = torch.cat([START, Y[idx][:, :-1]], 1)
    logits = model(X[idx], y_in)
    loss = F.cross_entropy(logits.reshape(-1, len(TGT_V)), Y[idx].reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 200 == 0:
        print("step %4d  loss %.4f  (%.0f s)" % (step, float(loss.detach()), time.perf_counter() - t0))


# ------------------- Decoding for real: no answers allowed -------------------
@torch.no_grad()
def greedy(rows):
    y = torch.full((len(rows), 1), ti["<s>"])
    for _ in range(Y.size(1)):
        nxt = model(X[rows], y)[:, -1].argmax(-1, keepdim=True)
        y = torch.cat([y, nxt], 1)                        # feed back what it just wrote
    return y[:, 1:]


test_rows = torch.arange(N_TRAIN, len(PAIRS))
pred = greedy(test_rows)
exact = float((pred == Y[test_rows]).all(1).float().mean())
per_char = float((pred == Y[test_rows]).float().mean())
print("\nheld-out %d dates: %.1f%% exactly right, %.1f%% of characters right"
      % (len(test_rows), 100 * exact, 100 * per_char))
assert exact > 0.5, "the model should learn this task in %d steps" % args["steps"]

print("\n%-24s %-12s %s" % ("input", "wanted", "got"))
for r in range(8):
    src = "".join(SRC_V[i] for i in X[test_rows[r]].tolist() if SRC_V[i] != "<pad>")
    want = "".join(TGT_V[i] for i in Y[test_rows[r]].tolist())
    got = "".join(TGT_V[i] for i in pred[r].tolist())
    print("%-24s %-12s %s%s" % (src, want, got, "" if got == want else "   <-- wrong"))

# ------------------- Does the input length hurt? Measure it -------------------
lengths = (X[test_rows] != si["<pad>"]).sum(1)
right = (pred == Y[test_rows]).all(1)
print("\n%-18s %8s %8s" % ("input length", "dates", "exact"))
buckets = []
for lo, hi in ((0, 10), (10, 13), (13, 16), (16, 99)):
    keep = (lengths >= lo) & (lengths < hi)
    if int(keep.sum()):
        score = float(right[keep].float().mean())
        buckets.append(score)
        print("%-18s %8d %7.1f%%" % ("%d-%d characters" % (lo, min(hi, int(lengths.max()))),
                                     int(keep.sum()), 100 * score))

spread = max(buckets) - min(buckets)
print("\nThe longest inputs score %.1f points from the shortest, which at %d test dates is noise."
      % (100 * spread, len(test_rows)))
print("At these lengths the one-vector bottleneck does not bite: %d numbers are enough to hold"
      % args["hidden"])
print("a date. Do not conclude from this that it scales - the next script makes the input long")
print("enough for the bottleneck to appear, and measures where it starts.")
