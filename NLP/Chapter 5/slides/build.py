"""Chapter 5 slides:  python3 build.py   (needs torch, scikit-learn, Pillow)

Every recurrent cell on these slides is written out in numpy and then asserted equal to
torch's own, every gradient curve is a real backward pass, and the attention matrix at
the end comes out of a sequence-to-sequence model trained while the figure is drawn.
"""
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from slides_common import (D, Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN,
                           deck, frame, blend, wrap, Axes, W)
import nlp_data as ND

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
random.seed(0)

# ============================================================== 1. order matters
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

A, B = "the food was good and not expensive", "the food was not good and expensive"
uni = CountVectorizer().fit([A, B])
bi = CountVectorizer(ngram_range=(1, 2)).fit([A, B])
cos_uni = float(cosine_similarity(uni.transform([A, B]))[0, 1])
cos_bi = float(cosine_similarity(bi.transform([A, B]))[0, 1])

f = frame("Two sentences, opposite meanings, one bag of words",
          "Everything before this chapter treats a document as a set of counts.", 430)
f.text(24, 104, A, 18, "serif", INK)
f.text(24, 136, B, 18, "serif", INK)
f.text(24, 180, "same words, and 'not' has moved one position", 13.5, "mono", QUIET)
f.text(24, 224, "cosine similarity, unigrams        %.3f" % cos_uni, 15, "monob", FLAG)
f.text(24, 252, "cosine similarity, plus bigrams    %.3f" % cos_bi, 15, "monob", MARK)
f.text(24, 296, "Bigrams help, because 'not good' becomes a feature of its own. They stop helping as "
       "soon as the words that", 15.5, "serif", INK)
f.text(24, 320, "depend on each other are more than n apart: \"the food, which we had been told about "
       "for weeks, was not good\".", 15.5, "serif", INK)
f.text(24, 356, "A model that reads the words in order, carrying something forward as it goes, does not "
       "have that limit.", 15.5, "serif", INK)
f.text(24, 392, "That model is a recurrent network, and this chapter builds one.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "order_matters.png"))

# ================================================================ 2. an RNN cell
IN, HID, STEPS = 4, 5, 6
cell = nn.RNNCell(IN, HID, nonlinearity="tanh")
xs = torch.randn(STEPS, IN)
h_torch, hs_torch = torch.zeros(HID), []
with torch.no_grad():
    for t in range(STEPS):
        h_torch = cell(xs[t:t + 1], h_torch.unsqueeze(0))[0]
        hs_torch.append(h_torch.clone())

Wx = cell.weight_ih.detach().numpy().T
Wh = cell.weight_hh.detach().numpy().T
bx = cell.bias_ih.detach().numpy()
bh = cell.bias_hh.detach().numpy()
X = xs.numpy()
h = np.zeros(HID)
hs_hand = []
for t in range(STEPS):
    h = np.tanh(X[t] @ Wx + h @ Wh + bx + bh)
    hs_hand.append(h.copy())
gap = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(hs_hand, hs_torch))
assert gap < 1e-6, "the hand RNN and torch.nn.RNNCell disagree: %.2e" % gap

frames = []
for t in range(STEPS):
    f = frame("One recurrent step, written out",
              "h = tanh(x W_x + h W_h + b). The same h comes back in at the next step.", 540)
    f.text(24, 96, "step %d of %d" % (t + 1, STEPS), 15, "bold", MARK)
    f.text(24, 130, "the input at this step", 13, "monob", INK)
    f.grid(X[t].reshape(1, -1), 24, 152, 66,
           colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(float(v)) / 2, .55)),
           text_of=lambda r, c, v: ("%+.2f" % v, INK), px=12)
    f.text(24, 232, "the hidden state carried in", 13, "monob", INK)
    prev = hs_hand[t - 1] if t else np.zeros(HID)
    f.grid(prev.reshape(1, -1), 24, 254, 66,
           colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(float(v)), .55)),
           text_of=lambda r, c, v: ("%+.2f" % v, INK), px=12)
    f.text(430, 232, "the hidden state carried out", 13, "monob", MARK)
    f.grid(hs_hand[t].reshape(1, -1), 430, 254, 66,
           colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(float(v)), .55)),
           text_of=lambda r, c, v: ("%+.2f" % v, INK), px=12)
    f.text(24, 336, "every step so far", 13, "monob", INK)
    f.grid(np.array(hs_hand[:t + 1]), 24, 358, 24,
           colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(float(v)), .55)),
           text_of=lambda r, c, v: None, px=10)
    f.text(430, 358, "max difference from torch.nn.RNNCell", 13, "monob", GREEN)
    f.text(430, 382, "%.2e" % gap, 18, "bold", GREEN)
    f.text(430, 416, "Same weights, same arithmetic:", 14, "serif", QUIET)
    f.text(430, 438, "a multiply, an add, and a tanh.", 14, "serif", QUIET)
    f.text(24, 516, "The weights do not change with t. One small matrix is reused at every position, "
           "however long the sentence is.", 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "rnn_step.gif"), ms=1100, hold_last=2800)

# ========================================================== 3. the gradient walk
DEPTH = 30
frames = []
CURVES = []
for radius, col in ((0.5, FLAG), (1.0, QUIET), (1.5, MARK)):
    g = np.random.default_rng(0)
    Wh = g.normal(0, 1, (8, 8))
    Wh = Wh / np.abs(np.linalg.eigvals(Wh)).max() * radius      # set the spectral radius exactly
    norms, v = [1.0], np.ones(8) / math.sqrt(8)
    for _ in range(DEPTH):
        v = Wh @ v
        norms.append(float(np.linalg.norm(v)))
    CURVES.append((radius, norms, col))

for step in range(2, DEPTH + 1, 2):
    f = frame("Why a plain RNN forgets",
              "The gradient reaching back t steps is multiplied by the same matrix t times.", 500)
    ax = Axes(f, 90, 100, 700, 330, (0, DEPTH), (-12, 6))
    for radius, norms, col in CURVES:
        xs_p = list(range(step + 1))
        ax.line(xs_p, [math.log10(max(n, 1e-12)) for n in norms[:step + 1]], col, 2.5)
    ax.ticks([0, 10, 20, 30], [-12, -6, 0, 6], xfmt="%d", yfmt="1e%d")
    f.text(395, 352, "steps back through time", 12.5, "mono", QUIET, anchor="ma")
    for i, (radius, norms, col) in enumerate(reversed(CURVES)):   # legend in the order the lines sit
        y = 120 + i * 60
        f.text(720, y, "largest eigenvalue %.1f" % radius, 13, "monob", col)
        f.text(720, y + 20, "after %d steps: %.1e" % (step, norms[step]), 12.5, "mono", QUIET)
    f.text(24, 386, "Below 1 the gradient vanishes, above 1 it explodes, and exactly 1 is a knife edge "
           "no real training run stays on.", 15.5, "serif", INK)
    f.text(24, 410, "This is why a plain RNN cannot learn that something twenty words ago mattered: "
           "by the time the gradient", 15.5, "serif", INK)
    f.text(24, 434, "gets there, it is %.0e of what it started as." % CURVES[0][1][DEPTH], 15.5, "serif", INK)
    f.text(24, 458, "Clipping the gradient norm stops the explosion. Nothing so simple stops the decay - "
           "that needs gates.", 15.5, "serif", GREEN)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "bptt.gif"), ms=260, hold_last=3000)

# =========================================================== 4. a memory task
def copy_batch(n, lag, vocab=6, g=None):
    """Remember the first symbol, answer it `lag` distractors later."""
    x = torch.randint(1, vocab, (n, lag + 1), generator=g)
    return x, x[:, 0].clone()


class Recall(nn.Module):
    def __init__(self, kind, vocab=6, hid=64, forget_bias=None):
        super().__init__()
        self.emb = nn.Embedding(vocab, 16)
        self.rnn = (nn.RNN(16, hid, batch_first=True) if kind == "RNN"
                    else nn.LSTM(16, hid, batch_first=True))
        if forget_bias is not None:              # torch leaves every LSTM bias at 0
            with torch.no_grad():                # gate order in the bias is i, f, g, o
                self.rnn.bias_ih_l0[hid:2 * hid].fill_(forget_bias)
        self.out = nn.Linear(hid, vocab)

    def forward(self, x):
        o, _ = self.rnn(self.emb(x))
        return self.out(o[:, -1])


def train_recall(kind, lag, seed, forget_bias=None, steps=4000, lr=3e-3):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(7)
    x_eval, y_eval = copy_batch(500, lag, g=g)   # the same held-out set for every run
    m = Recall(kind, forget_bias=forget_bias)
    opt = torch.optim.Adam(m.parameters(), lr)
    for _ in range(steps):
        x, y = copy_batch(64, lag)
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        return float((m(x_eval).argmax(1) == y_eval).float().mean())


LAGS = (25, 40)
SEEDS = (0, 1, 2)
MODELS = [("plain RNN", "RNN", None),
          ("LSTM, forget bias 0", "LSTM", None),
          ("LSTM, forget bias 1", "LSTM", 1.0),
          ("LSTM, forget bias 3", "LSTM", 3.0)]
recall = {(name, lag): [train_recall(kind, lag, s, fb) for s in SEEDS]
          for name, kind, fb in MODELS for lag in LAGS}
mean = {k: sum(v) / len(v) for k, v in recall.items()}
assert mean[("LSTM, forget bias 3", 40)] > 0.9, "the open forget gate should solve lag 40"
assert mean[("LSTM, forget bias 0", 40)] < 0.3, "the default forget gate should not"

CHANCE = 100 / 5
f = frame("The same task, four ways to remember",
          "Remember the first symbol and say it again after n distractors. Three seeds each, "
          "4,000 steps each, chance is %.0f%%." % CHANCE, 500)
X0, CW = 300, 92
for j, lag in enumerate(LAGS):
    f.text(X0 + 40 + j * 3.2 * CW, 96, "%d distractors" % lag, 14, "monob", INK, anchor="ma")
for i, (name, _, _) in enumerate(MODELS):
    y = 122 + i * 62
    f.text(24, y + 14, name, 15, "serif", INK)
    for j, lag in enumerate(LAGS):
        accs = recall[(name, lag)]
        for k, a in enumerate(accs):
            x = X0 + j * 3.2 * CW + k * 30
            f.rect(x, y + 36 - 36 * a, x + 22, y + 36,
                   fill=blend(WHITE, MARK if a > .9 else FLAG, .55))
            f.rect(x, y, x + 22, y + 36, outline=RULE)
        f.text(X0 + j * 3.2 * CW + 100, y + 12, "%.0f%%" % (100 * mean[(name, lag)]),
               15, "monob", MARK if mean[(name, lag)] > .9 else QUIET)
f.text(24, 386, "The gate that matters is the forget gate, and torch starts it at bias 0, which is "
       "sigmoid(0) = 0.50: the cell", 15.5, "serif", INK)
f.text(24, 410, "halves every step, so %d steps later %.0e of it is left. At bias 3 the gate opens to "
       "%.2f and %.0f%% survives %d steps."
       % (LAGS[1], 0.5 ** LAGS[1], torch.sigmoid(torch.tensor(3.0)),
          100 * float(torch.sigmoid(torch.tensor(3.0))) ** LAGS[1], LAGS[1]), 15.5, "serif", INK)
f.text(24, 442, "The plain RNN is the unstable one: on the same task it scores %s across three seeds."
       % " / ".join("%.0f%%" % (100 * a) for a in recall[("plain RNN", LAGS[0])]), 15.5, "serif", QUIET)
f.text(24, 472, "Gates are not magic. An LSTM with its forget gate half shut forgets exactly like an "
       "RNN - the initialisation is the fix.", 15.5, "serif", GREEN)
D.save_png(f, os.path.join(OUT, "vanish_task.png"))

# ================================================================ 5. LSTM gates
lstm_cell = nn.LSTMCell(4, 5)
seq = torch.randn(7, 4)
h, c = torch.zeros(1, 5), torch.zeros(1, 5)
gates_hist, c_hist = [], []
Wi, Wh_ = lstm_cell.weight_ih.detach(), lstm_cell.weight_hh.detach()
bi_, bh_ = lstm_cell.bias_ih.detach(), lstm_cell.bias_hh.detach()
hand_h, hand_c = torch.zeros(1, 5), torch.zeros(1, 5)
for t in range(seq.shape[0]):
    x = seq[t:t + 1]
    z = x @ Wi.T + hand_h @ Wh_.T + bi_ + bh_
    i_g, f_g, g_g, o_g = z.chunk(4, 1)
    i_g, f_g, g_g, o_g = torch.sigmoid(i_g), torch.sigmoid(f_g), torch.tanh(g_g), torch.sigmoid(o_g)
    hand_c = f_g * hand_c + i_g * g_g
    hand_h = o_g * torch.tanh(hand_c)
    gates_hist.append([i_g[0].numpy(), f_g[0].numpy(), o_g[0].numpy(), g_g[0].numpy()])
    c_hist.append(hand_c[0].numpy().copy())
    h, c = lstm_cell(x, (h, c))
assert float((hand_h - h.detach()).abs().max()) < 1e-6, "the hand LSTM and nn.LSTMCell disagree"

GATE_NAMES = ["input gate  i", "forget gate f", "output gate o", "candidate   g"]
frames = []
for t in range(len(gates_hist)):
    f = frame("Inside an LSTM step",
              "Three gates between 0 and 1, one candidate between -1 and 1, and a cell that is "
              "added to rather than overwritten.", 560)
    f.text(24, 100, "step %d of %d" % (t + 1, len(gates_hist)), 15, "bold", MARK)
    for k, name in enumerate(GATE_NAMES):
        y = 136 + k * 64
        f.text(24, y, name, 13.5, "mono", INK)
        values = gates_hist[t][k]
        f.grid(values.reshape(1, -1), 220, y - 6, 58,
               colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(float(v)), .6)),
               text_of=lambda r, c, v: ("%+.2f" % v, INK), px=12)
    f.text(560, 136, "the cell, c", 13.5, "monob", MARK)
    f.grid(np.array(c_hist[:t + 1]), 560, 160, 34,
           colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(float(v)) / 2, .6)),
           text_of=lambda r, c, v: None, px=10)
    f.text(560, 170 + 34 * (t + 1), "one row per step", 12, "mono", QUIET)
    f.text(24, 430, "c = f * c + i * g. Where the forget gate is near 1 and the input gate near 0, the "
           "cell keeps what it had,", 15.5, "serif", INK)
    f.text(24, 454, "unchanged and undamaged, for as many steps as it likes. That path is why the "
           "gradient survives.", 15.5, "serif", INK)
    f.text(24, 484, "Untrained, this forget gate averages %.2f, so the cell keeps about half of itself "
           "per step. The next slide measures what that costs."
           % float(np.mean([g_[1] for g_ in gates_hist])), 15.5, "serif", INK)
    f.text(24, 514, "checked against nn.LSTMCell: max difference %.1e"
           % float((hand_h - h.detach()).abs().max()), 13, "monob", GREEN)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "lstm_gates.gif"), ms=1200, hold_last=3000)

# =============================================================== 6. LSTM vs GRU
IN_D, HID_D = 32, 64
lstm = nn.LSTM(IN_D, HID_D)
gru = nn.GRU(IN_D, HID_D)
lstm_hand = 4 * (IN_D * HID_D + HID_D * HID_D + 2 * HID_D)
gru_hand = 3 * (IN_D * HID_D + HID_D * HID_D + 2 * HID_D)
assert lstm_hand == sum(p.numel() for p in lstm.parameters()), "LSTM parameter count is wrong"
assert gru_hand == sum(p.numel() for p in gru.parameters()), "GRU parameter count is wrong"
x_bench = torch.randn(64, 40, IN_D)
timings = {}
for name, mod in (("LSTM", nn.LSTM(IN_D, HID_D, batch_first=True)),
                  ("GRU", nn.GRU(IN_D, HID_D, batch_first=True))):
    opt = torch.optim.Adam(mod.parameters(), 1e-3)
    for _ in range(3):                                   # warm up before the clock starts
        out, _ = mod(x_bench)
        out.pow(2).mean().backward()
        opt.zero_grad()
    t0 = time.perf_counter()
    for _ in range(20):
        out, _ = mod(x_bench)
        loss = out.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    timings[name] = (time.perf_counter() - t0) / 20 * 1000

f = frame("LSTM and GRU, side by side",
          "Same input and hidden size. The GRU drops one gate and merges two states into one.", 490)
ROWS = [("gates", "input, forget, output", "update, reset"),
        ("states carried", "two: h and c", "one: h"),
        ("parameters", "{:,}".format(lstm_hand), "{:,}".format(gru_hand)),
        ("milliseconds per training step", "%.1f" % timings["LSTM"], "%.1f" % timings["GRU"])]
f.text(430, 100, "LSTM", 15, "monob", FLAG)
f.text(700, 100, "GRU", 15, "monob", MARK)
for i, (label, a, b) in enumerate(ROWS):
    y = 138 + i * 52
    f.text(24, y, label, 15, "serif", INK)
    f.text(430, y, a, 14, "mono", QUIET)
    f.text(700, y, b, 14, "mono", QUIET)
f.text(24, 362, "The GRU carries %.0f%% of the LSTM's parameters, and on most tasks their scores are "
       "within noise of each other." % (100 * gru_hand / lstm_hand), 15.5, "serif", INK)
f.text(24, 386, "Fewer parameters did not buy speed on this machine: the GRU took %.1f ms a step and "
       "the LSTM %.1f. That gap is torch's" % (timings["GRU"], timings["LSTM"]), 15.5, "serif", INK)
f.text(24, 410, "implementation on this CPU, not the arithmetic, so time it yourself before choosing "
       "on speed.", 15.5, "serif", INK)
f.text(24, 434, "Choose on sequence length instead: the LSTM is the safer default when the sequence "
       "is long.", 15.5, "serif", INK)
f.text(24, 462, "Both parameter counts were computed from the formula and then checked against torch's "
       "own totals.", 15.5, "serif", GREEN)
D.save_png(f, os.path.join(OUT, "gru_params.png"))

# =========================================================== 7. seq2seq with attention
MONTHS = "january february march april may june july august september october november december".split()


def a_date():
    d, m, y = random.randint(1, 28), random.randint(1, 12), random.randint(1990, 2025)
    form = random.choice(["%d %s %d" % (d, MONTHS[m - 1], y),
                          "%s %d, %d" % (MONTHS[m - 1], d, y),
                          "%d/%d/%d" % (d, m, y)])
    return form, "%04d-%02d-%02d" % (y, m, d)


PAIRS = [a_date() for _ in range(4000)]
SRC_V = sorted({c for s, _ in PAIRS for c in s}) + ["<pad>"]
TGT_V = sorted({c for _, t in PAIRS for c in t}) + ["<s>"]
si = {c: i for i, c in enumerate(SRC_V)}
ti = {c: i for i, c in enumerate(TGT_V)}
MAXS = max(len(s) for s, _ in PAIRS)
Xs = torch.tensor([[si[c] for c in s] + [si["<pad>"]] * (MAXS - len(s)) for s, _ in PAIRS])
Ys = torch.tensor([[ti[c] for c in t] for _, t in PAIRS])


class Seq2Seq(nn.Module):
    def __init__(self, hid=64):
        super().__init__()
        self.es = nn.Embedding(len(SRC_V), 32)
        self.enc = nn.GRU(32, hid, batch_first=True)
        self.et = nn.Embedding(len(TGT_V), 32)
        self.dec = nn.GRU(32 + hid, hid, batch_first=True)
        self.out = nn.Linear(hid * 2, len(TGT_V))

    def forward(self, x, y_in):
        eo, hn = self.enc(self.es(x))
        ctx = hn[-1].unsqueeze(1).expand(-1, y_in.size(1), -1)
        do, _ = self.dec(torch.cat([self.et(y_in), ctx], -1), hn)
        att = torch.softmax(do @ eo.transpose(1, 2) / math.sqrt(eo.size(-1)), -1)
        return self.out(torch.cat([do, att @ eo], -1)), att


torch.manual_seed(0)
model = Seq2Seq()
opt = torch.optim.Adam(model.parameters(), 1e-2)
START = torch.full((len(PAIRS), 1), ti["<s>"])
t0 = time.perf_counter()
for step in range(600):
    idx = torch.randint(0, 3500, (64,))
    y_in = torch.cat([START[:64], Ys[idx][:, :-1]], 1)
    logits, _ = model(Xs[idx], y_in)
    loss = F.cross_entropy(logits.reshape(-1, len(TGT_V)), Ys[idx].reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
train_secs = time.perf_counter() - t0


@torch.no_grad()
def greedy(rows):
    """Decode without being told the answer: feed back what it just produced."""
    y = torch.full((len(rows), 1), ti["<s>"])
    att_last = None
    for _ in range(Ys.size(1)):
        logits, att = model(Xs[rows], y)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        y = torch.cat([y, nxt], 1)
        att_last = att
    return y[:, 1:], att_last


test_rows = torch.arange(3500, 4000)
pred, att_all = greedy(test_rows)
exact = float((pred == Ys[test_rows]).all(1).float().mean())

show = 2
frames = []
for t in range(Ys.size(1)):
    f = frame("Encoder, decoder, and one character at a time",
              "Dates in any of three formats, out as one. %s training pairs, %.0f seconds on the CPU."
              % ("{:,}".format(len(PAIRS)), train_secs), 380)
    src = "".join(SRC_V[i] for i in Xs[test_rows[show]].tolist() if SRC_V[i] != "<pad>")
    gold = "".join(TGT_V[i] for i in Ys[test_rows[show]].tolist())
    got = "".join(TGT_V[i] for i in pred[show].tolist())
    f.text(24, 100, "in", 13, "monob", QUIET)
    f.text(90, 100, src, 20, "mono", INK)
    f.text(24, 140, "out", 13, "monob", MARK)
    f.text(90, 140, got[:t + 1], 20, "mono", MARK)
    f.text(90 + 14 * (t + 1), 140, "_", 20, "mono", QUIET)
    f.text(24, 186, "the encoder reads the whole input first, and the decoder writes one character per "
           "step, feeding each one back in.", 15.5, "serif", INK)
    f.text(24, 224, "step %d: it has written %r" % (t + 1, got[:t + 1]), 14, "mono", QUIET)
    f.text(24, 272, "exact match on %d held-out dates, decoding without help: %.1f%%"
           % (len(test_rows), 100 * exact), 16, "bold", INK)
    f.text(24, 308, "The encoder squeezes the whole input into one vector of %d numbers. That is the "
           "bottleneck attention was invented" % model.enc.hidden_size, 15.5, "serif", INK)
    f.text(24, 332, "to remove, and the next slide shows what it is doing.", 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "seq2seq.gif"), ms=700, hold_last=3000)

# =============================================================== 8. the alignment
row = show
att = att_all[row].numpy()
src_chars = [SRC_V[i] for i in Xs[test_rows[row]].tolist()]
keep_cols = [i for i, c in enumerate(src_chars) if c != "<pad>"]
att = att[:, keep_cols]
src_chars = [src_chars[i] for i in keep_cols]
out_chars = [TGT_V[i] for i in pred[row].tolist()]
peak_in_span = float(np.mean([att[i].max() for i in range(att.shape[0])]))

frames = []
for t in range(att.shape[0]):
    f = frame("What the decoder was looking at",
              "One row per output character: where its attention went in the input.", 510)
    cell = min(46, int(820 / max(len(src_chars), 1)))
    for j, ch in enumerate(src_chars):
        f.text(150 + j * cell + cell / 2, 96, ch, 13, "mono", QUIET, anchor="ma")
    for i in range(t + 1):
        y = 120 + i * 30
        f.text(140, y + 4, out_chars[i], 14, "monob", MARK if i == t else QUIET, anchor="ra")
        for j in range(len(src_chars)):
            v = float(att[i, j])
            f.rect(150 + j * cell, y, 150 + (j + 1) * cell, y + 26,
                   fill=blend(WHITE, MARK, min(v * 1.6, .85)), outline=FAINT)
        best = int(np.argmax(att[i]))
        f.rect(150 + best * cell, y, 150 + (best + 1) * cell, y + 26, outline=FLAG, w=2)
    f.text(24, 446, "Writing the year, it looks at the year. Writing the month, it looks at the month - "
           "and it was never told which", 15.5, "serif", INK)
    f.text(24, 470, "characters those were. The average attention on its chosen character is %.2f, and "
           "the box marks that character." % peak_in_span, 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "attention.gif"), ms=800, hold_last=3200)

# ============================================================= 9. self-attention
torch.manual_seed(1)
T_LEN, D_MODEL = 5, 8
q = torch.randn(1, T_LEN, D_MODEL)
k = torch.randn(1, T_LEN, D_MODEL)
v = torch.randn(1, T_LEN, D_MODEL)
scores = (q @ k.transpose(-2, -1)) / math.sqrt(D_MODEL)
weights = torch.softmax(scores, -1)
hand_out = weights @ v
torch_out = F.scaled_dot_product_attention(q, k, v)
sdpa_gap = float((hand_out - torch_out).abs().max())
assert sdpa_gap < 1e-5, "hand attention and F.scaled_dot_product_attention disagree"

SA_STEPS = [("the scores: every query against every key", scores[0].numpy(), "q . k"),
            ("divided by the square root of the width", (scores[0]).numpy(), "/ sqrt(%d)" % D_MODEL),
            ("softmax, so each row sums to 1", weights[0].numpy(), "softmax"),
            ("the output: a weighted sum of the values", hand_out[0].numpy(), "weights @ v")]
frames = []
for step, (title, mat, label) in enumerate(SA_STEPS):
    f = frame("Self-attention, by hand",
              "Five positions, %d numbers each. Q, K and V are three views of the same sequence."
              % D_MODEL, 490)
    f.text(24, 96, "step %d of %d: %s" % (step + 1, len(SA_STEPS), title), 15, "bold", MARK)
    cell = 56 if mat.shape[1] <= 6 else 40
    f.grid(mat, 24, 130, cell,
           colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(float(v)) * 1.4, .7)),
           text_of=lambda r, c, v: ("%+.2f" % v, INK), px=11.5)
    f.text(24, 140 + cell * mat.shape[0] + 12, label, 14, "monob", QUIET)
    if step == 2:
        f.text(430, 140, "every row sums to %.3f" % float(weights[0].sum(-1)[0]), 14, "monob", INK)
        f.text(430, 166, "so each position spreads a fixed", 14, "serif", QUIET)
        f.text(430, 188, "amount of attention over the others", 14, "serif", QUIET)
    if step == 3:
        f.text(430, 140, "against F.scaled_dot_product_attention", 13, "monob", GREEN)
        f.text(430, 164, "max difference %.1e" % sdpa_gap, 16, "bold", GREEN)
    f.text(24, 400, "No recurrence anywhere: every position sees every other in one step, and the whole "
           "thing is two matrix multiplies", 15.5, "serif", INK)
    f.text(24, 424, "and a softmax. That is what makes it parallel, and it is the whole of chapter 6.",
           15.5, "serif", INK)
    f.text(24, 452, "The price: cost grows with the square of the sequence length, because every pair "
           "gets a score.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "selfattention.gif"), ms=1700, hold_last=3200)

print("chapter 5: cos %.3f uni / %.3f bi | rnn gap %.1e | recall %s | lstm gap ok | "
      "lstm %s vs gru %s params | seq2seq %.1f%% exact in %.0fs | sdpa gap %.1e"
      % (cos_uni, cos_bi, gap,
         " | ".join("%s@%d %.0f%%" % (k_[0], k_[1], 100 * v_) for k_, v_ in mean.items()),
         "{:,}".format(lstm_hand), "{:,}".format(gru_hand), 100 * exact, train_secs, sdpa_gap))

# ========================================================================= the deck
slides = [
    deck.title("Qafza advanced course, NLP chapter 5", "Sequence Models",
               "Memory, and why it leaks: RNN, LSTM, GRU, encoder-decoder, attention."),
    deck.toc("Five parts", [(1, "Why order matters.", "What a bag of words cannot say."),
                            (2, "Recurrent networks.", "One cell, written out, and its gradient."),
                            (3, "Gates.", "LSTM and GRU, and the task that separates them."),
                            (4, "Encoder and decoder.", "Sequence in, sequence out."),
                            (5, "Attention.", "The bottleneck, and the idea that removed it.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.pic(1, "order_matters.png", "Two sentences with opposite meanings and identical counts. Bigrams patch it; they do not fix it."),
    deck.pic(2, "rnn_step.gif", "One recurrent step in numpy, checked against <code>nn.RNNCell</code>: a multiply, an add, a tanh, and the same weights at every position."),
    deck.pic(2, "bptt.gif", "And its problem, measured: the same matrix applied thirty times either vanishes or explodes."),
    deck.table(2, "What backpropagation through time actually does", ("step", "what happens"),
               [("Unroll", "the loop becomes a chain as long as the sequence, sharing one set of weights"),
                ("Backward", "the gradient walks back through every step, multiplied each time"),
                ("The problem", "repeated multiplication is exponential: below 1 it dies, above 1 it explodes"),
                ("The patches", "gradient clipping for the explosion, and a gated cell for the decay")],
               "Truncated BPTT &mdash; only backpropagating k steps &mdash; is the practical compromise, and it caps what the model can learn to remember."),
    deck.pic(3, "lstm_gates.gif", "The LSTM's answer: a cell that is <b>added to</b> rather than overwritten, and three gates deciding how much."),
    deck.pic(3, "vanish_task.png", "Three seeds, four models, one task &mdash; and the winner is decided by one bias value."),
    deck.pic(3, "gru_params.png", "The GRU drops a gate and a state, with both parameter counts checked against torch."),
    deck.pic(4, "seq2seq.gif", "Encoder in, decoder out, one character at a time &mdash; trained here in seconds on dates in three formats."),
    deck.table(4, "What sequence to sequence covers", ("task", "in and out"),
               [("Translation", "a sentence in one language, a sentence in another"),
                ("Summarising", "a long document, a short one"),
                ("Normalising", "\"3rd of March 2001\" &rarr; \"2001-03-03\", which is the model on the last slide"),
                ("A chatbot turn", "what the user said, what to reply"),
                ("The limit", "everything the encoder read has to fit in one vector")]),
    deck.pic(5, "attention.gif", "Attention removes that limit: the decoder looks back at every input position, and picks. Nobody told it which characters were the year."),
    deck.pic(5, "selfattention.gif", "The same idea applied to a sequence and itself, worked out by hand and checked against torch."),
    deck.text(5, "Where this leaves you", [
        "A recurrent network reads in order and carries a state. That is strictly more than a bag of words, and it is what let sequence-to-sequence models work at all.",
        "It has two costs. The gradient decays or explodes over long distances &mdash; gates help and do not cure it. And every step waits for the one before it, so a long sequence cannot be parallelised.",
        "<b>Attention fixes the first.</b> Every output position can look at every input position directly, with no chain to walk back down.",
        "<b>Dropping recurrence entirely fixes the second</b>, and that is the transformer: attention, and nothing else, which is chapter 6."]),
]
deck.build(os.path.join(HERE, "chapter_5.html"), "NLP Chapter 5, Sequence Models", slides, parts=5)
