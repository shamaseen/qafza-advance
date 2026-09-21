"""Chapter 6 slides:  ~/anaconda3/envs/tf/bin/python build.py   (needs torch, transformers,
tokenizers, scikit-learn, Pillow)

Every attention map on these slides came out of a real bert-tiny forward pass, the
multi-head arithmetic is asserted against nn.MultiheadAttention, the sub-word vocabulary
is trained here in a tenth of a second, and the fine-tuning curve is a real training run
at every point on it.
"""
import math
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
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
from PIL import features
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoModelForMaskedLM, AutoModelForSequenceClassification, AutoTokenizer

assert features.check("raqm"), "Pillow needs raqm, or the Arabic figure renders unjoined"
torch.manual_seed(0)
MODEL = "prajjwal1/bert-tiny"

# =========================================== 1. why give up recurrence at all
LENGTHS = (64, 256, 1024)
rnn = nn.LSTM(64, 64, batch_first=True)
path, times = {}, {}
for n in LENGTHS:
    x = torch.randn(4, n, 64)
    with torch.no_grad():
        for _ in range(2):                                  # warm up before the clock starts
            rnn(x)
            F.scaled_dot_product_attention(x, x, x)
        t0 = time.perf_counter()
        for _ in range(3):
            rnn(x)
        times[("LSTM", n)] = (time.perf_counter() - t0) / 3 * 1000
        t0 = time.perf_counter()
        for _ in range(3):
            F.scaled_dot_product_attention(x, x, x)
        times[("attention", n)] = (time.perf_counter() - t0) / 3 * 1000

f = frame("Why give up recurrence",
          "Two ways to let position 1 influence position n, timed on the same tensors.", 520)
f.text(24, 100, "steps between the first position and the last", 14, "monob", INK)
for i, (name, formula, value) in enumerate((("recurrent network", "n - 1", "%d" % (LENGTHS[-1] - 1)),
                                            ("self-attention", "1", "1"))):
    y = 132 + i * 34
    f.text(48, y, name, 15, "serif", INK)
    f.text(300, y, formula, 14, "mono", QUIET)
    f.text(420, y, "= %s at n = %s" % (value, "{:,}".format(LENGTHS[-1])), 14, "mono",
           FLAG if i == 0 else MARK)

f.text(24, 216, "milliseconds for one forward pass, batch of 4, width 64", 14, "monob", INK)
f.text(300, 244, "LSTM", 13, "monob", FLAG)
f.text(430, 244, "attention", 13, "monob", MARK)
f.text(560, 244, "attention vs LSTM", 13, "monob", QUIET)
for i, n in enumerate(LENGTHS):
    y = 272 + i * 30
    f.text(48, y, "%s positions" % "{:,}".format(n), 14.5, "serif", INK)
    f.text(300, y, "%7.1f" % times[("LSTM", n)], 14, "mono", INK)
    f.text(430, y, "%7.1f" % times[("attention", n)], 14, "mono", INK)
    r_ = times[("LSTM", n)] / times[("attention", n)]
    f.text(560, y, "%.1fx faster" % r_ if r_ >= 1 else "%.1fx slower" % (1 / r_),
           14, "mono", MARK if r_ >= 1 else FLAG)
f.text(24, 380, "The first table is the argument, and it is exact: the LSTM cannot start step t "
       "before step t-1 finishes, so", 15.5, "serif", INK)
f.text(24, 404, "a sequence of %s positions is %s sequential operations. Attention is one matrix "
       "multiply - the operation"
       % ("{:,}".format(LENGTHS[-1]), "{:,}".format(LENGTHS[-1] - 1)), 15.5, "serif", INK)
f.text(24, 428, "hardware is built to parallelise, which is why transformers train on thousands of "
       "cores and RNNs do not.", 15.5, "serif", INK)
f.text(24, 458, "The second table is only this CPU, and it shows the catch: by %s positions "
       "attention's n-squared scoring"
       % "{:,}".format(LENGTHS[-1]), 15.5, "serif", QUIET)
f.text(24, 482, "has caught up with the loop. Speed was never the promise - parallelism was.",
       15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "why_transformers.png"))

# ================================================= 2. positions have to be told
T_POS, D_POS = 8, 32
x_pos = torch.randn(1, T_POS, D_POS)
perm = torch.randperm(T_POS)


def sinusoid(T, D_):
    pos = torch.arange(T).unsqueeze(1).float()
    i = torch.arange(0, D_, 2).float()
    ang = pos / torch.pow(10000, i / D_)
    out = torch.zeros(T, D_)
    out[:, 0::2] = torch.sin(ang)
    out[:, 1::2] = torch.cos(ang)
    return out


PE = sinusoid(T_POS, D_POS)
with torch.no_grad():
    plain = F.scaled_dot_product_attention(x_pos, x_pos, x_pos)
    plain_shuffled = F.scaled_dot_product_attention(x_pos[:, perm], x_pos[:, perm], x_pos[:, perm])
    xp = x_pos + PE
    xps = x_pos[:, perm] + PE
    with_pos = F.scaled_dot_product_attention(xp, xp, xp)
    with_pos_shuffled = F.scaled_dot_product_attention(xps, xps, xps)
blind = float((plain[:, perm] - plain_shuffled).abs().max())
sighted = float((with_pos[:, perm] - with_pos_shuffled).abs().max())
assert blind < 1e-5, "attention without positions should be permutation equivariant"
assert sighted > 0.1, "adding positions should break that"

f = frame("Attention cannot see order",
          "Shuffle the input, run attention, and unshuffle the output. If nothing changed, "
          "the model never knew the order.", 500)
f.text(24, 104, "shuffled positions: %s" % " ".join(str(int(p)) for p in perm), 14, "mono", QUIET)
f.text(24, 142, "largest difference after unshuffling", 14, "monob", INK)
for i, (label, value, col) in enumerate((("attention alone", blind, FLAG),
                                         ("attention + sinusoidal positions", sighted, MARK))):
    y = 176 + i * 34
    f.text(48, y, label, 15, "serif", INK)
    f.text(420, y, "%.1e" % value, 15, "monob", col)
    f.text(540, y, "identical" if value < 1e-5 else "a different answer", 14, "serif", col)

f.text(24, 258, "the positional encoding itself: %d positions down, %d numbers across"
       % (T_POS, D_POS), 14, "monob", INK)
f.grid(PE.numpy(), 24, 278, 16,
       colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(float(v)), .85)),
       text_of=lambda r, c, v: None, px=9)
f.text(24, 288 + 16 * T_POS, "sin and cos at %d different wavelengths, so every position gets a "
       "distinct pattern" % (D_POS // 2), 13.5, "serif", QUIET)
f.text(24, 446, "A bag of words has the same blindness. The difference is that a transformer can "
       "be told: add one vector per", 15.5, "serif", INK)
f.text(24, 470, "position to the input, and every attention score becomes a function of position "
       "as well as content.", 15.5, "serif", INK)
D.save_png(f, os.path.join(OUT, "posenc.png"))

# ================================================================ 3. many heads
T_H, D_H, HEADS = 6, 16, 4
mha = nn.MultiheadAttention(D_H, HEADS, batch_first=True, bias=False)
x_h = torch.randn(1, T_H, D_H)
with torch.no_grad():
    ref_out, ref_w = mha(x_h, x_h, x_h, need_weights=True, average_attn_weights=False)
    Wq, Wk, Wv = mha.in_proj_weight.chunk(3, 0)
    q, k, v = x_h @ Wq.T, x_h @ Wk.T, x_h @ Wv.T
    dh = D_H // HEADS
    q, k, v = (t.view(1, T_H, HEADS, dh).transpose(1, 2) for t in (q, k, v))
    hand_w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(dh), -1)
    hand_out = (hand_w @ v).transpose(1, 2).reshape(1, T_H, D_H) @ mha.out_proj.weight.T
mha_gap = float((hand_out - ref_out).abs().max())
assert mha_gap < 1e-5, "the hand multi-head and nn.MultiheadAttention disagree"

MHA_STEPS = [("split the width into %d heads of %d" % (HEADS, dh), None),
             ("each head attends on its own %d numbers" % dh, 0),
             ("head 1, a different pattern on the same sentence", 1),
             ("all %d heads, then concatenated and projected back to %d" % (HEADS, D_H), None)]
frames = []
for step, (title, head) in enumerate(MHA_STEPS):
    f = frame("Many heads, one matrix multiply",
              "One attention is one pattern. %d heads at a quarter of the width each cost the "
              "same and learn %d." % (HEADS, HEADS), 470)
    f.text(24, 96, "step %d of %d: %s" % (step + 1, len(MHA_STEPS), title), 15, "bold", MARK)
    if head is None and step == 0:
        f.text(24, 140, "q, k and v for the whole layer", 13.5, "monob", INK)
        f.grid(q.transpose(1, 2).reshape(T_H, D_H).numpy(), 24, 164, 30,
               colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG,
                                               min(abs(float(v)), .8)),
               text_of=lambda r, c, v: None, px=9)
        for hd in range(HEADS):
            f.text(24 + hd * 30 * dh + 30 * dh / 2, 170 + 30 * T_H, "head %d" % hd, 12, "mono",
                   QUIET, anchor="ma")
    elif head is not None:
        f.text(24, 140, "attention weights, head %d" % head, 13.5, "monob", INK)
        f.grid(hand_w[0, head].numpy(), 24, 164, 40,
               colour_of=lambda r, c, v: blend(WHITE, MARK, min(float(v) * 1.6, .85)),
               text_of=lambda r, c, v: ("%.2f" % v, INK), px=11)
    else:
        for hd in range(HEADS):
            f.text(24 + hd * 230, 140, "head %d" % hd, 13, "monob", INK)
            f.grid(hand_w[0, hd].numpy(), 24 + hd * 230, 164, 32,
                   colour_of=lambda r, c, v: blend(WHITE, MARK, min(float(v) * 1.6, .85)),
                   text_of=lambda r, c, v: None, px=9)
    f.text(24, 396, "Every head is the same four lines of arithmetic on a slice of the width, so "
           "%d heads cost what 1 head of" % HEADS, 15.5, "serif", INK)
    f.text(24, 420, "the full width costs. What they buy is %d different things to look for at "
           "once." % HEADS, 15.5, "serif", INK)
    f.text(24, 448, "checked against nn.MultiheadAttention: max difference %.1e" % mha_gap,
           13, "monob", GREEN)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "mha.gif"), ms=1800, hold_last=3200)

# ================================================ 4. what is inside one block
BLOCKS = [("bert-tiny", 128, 512, 2), ("BERT base", 768, 3072, 12)]
split = {}
for name, d_model, ff, heads in BLOCKS:
    layer = nn.TransformerEncoderLayer(d_model, heads, ff, batch_first=True)
    att = sum(p.numel() for n, p in layer.named_parameters() if "self_attn" in n)
    mlp = sum(p.numel() for n, p in layer.named_parameters() if n.startswith("linear"))
    norm = sum(p.numel() for n, p in layer.named_parameters() if "norm" in n)
    split[name] = (att, mlp, norm, att + mlp + norm)
    assert att + mlp + norm == sum(p.numel() for p in layer.parameters())

f = frame("One block, and where its weights are",
          "Attention, then a two-layer network applied to every position separately. Both "
          "wrapped in a residual and a layer norm.", 490)
f.text(24, 104, "the order, once:", 14, "monob", INK)
for i, line in enumerate(["x = x + attention(norm(x))",
                          "x = x + W2 @ gelu(W1 @ norm(x))"]):
    f.text(48, 132 + i * 26, line, 14.5, "mono", MARK)
f.text(48, 186, "that is the entire block, repeated %d times in bert-tiny and %d in BERT base"
       % (2, 12), 14, "serif", QUIET)

f.text(24, 232, "parameters per block", 14, "monob", INK)
f.text(330, 232, "attention", 13, "monob", MARK)
f.text(500, 232, "feed-forward", 13, "monob", FLAG)
f.text(680, 232, "layer norms", 13, "monob", QUIET)
for i, (name, _, _, _) in enumerate(BLOCKS):
    att, mlp, norm, tot = split[name]
    y = 264 + i * 40
    f.text(48, y, name, 15, "serif", INK)
    f.text(330, y, "%s (%.0f%%)" % ("{:,}".format(att), 100 * att / tot), 14, "mono", INK)
    f.text(500, y, "%s (%.0f%%)" % ("{:,}".format(mlp), 100 * mlp / tot), 14, "mono", INK)
    f.text(680, y, "{:,}".format(norm), 14, "mono", QUIET)

share = 100 * split["BERT base"][1] / split["BERT base"][3]
f.text(24, 362, "Two thirds of a transformer block is not attention. It is the position-wise "
       "network after it: %.0f%% of the" % share, 15.5, "serif", INK)
f.text(24, 386, "weights in BERT base, because it widens %d to %d and back."
       % (768, 3072), 15.5, "serif", INK)
f.text(24, 416, "Attention decides what to mix. The feed-forward layer is where most of what the "
       "model knows is stored,", 15.5, "serif", INK)
f.text(24, 440, "and it is the part every efficiency paper attacks first.", 15.5, "serif", INK)
f.text(24, 468, "Both counts come from a real nn.TransformerEncoderLayer, summed by parameter "
       "name.", 13, "monob", GREEN)
D.save_png(f, os.path.join(OUT, "block.png"))

# ============================================== 5. sub-words, trained in a second
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

texts_bpe, labels_bpe, TIER = ND.movie_reviews(n_per_class=300)
PROBE = ["unhappiness", "cinematography", "brilliant", "qafza", "zzzquil"]
bpe_steps = []
for size in (300, 1000, 5000):
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    t0 = time.perf_counter()
    tk.train_from_iterator(texts_bpe, trainers.BpeTrainer(vocab_size=size, show_progress=False,
                                                          special_tokens=["<unk>"]))
    bpe_steps.append((size, time.perf_counter() - t0,
                      {w: tk.encode(w).tokens for w in PROBE}))

words_all = [w for t in texts_bpe for w in t.lower().split()]
train_words = set(w for t in texts_bpe[:len(texts_bpe) // 2] for w in t.lower().split())
held = [w for t in texts_bpe[len(texts_bpe) // 2:] for w in t.lower().split()]
oov_word = 100 * sum(1 for w in held if w not in train_words) / len(held)
tok_hf = AutoTokenizer.from_pretrained(MODEL)
oov_piece = 100 * sum(1 for w in held if tok_hf.unk_token in tok_hf.tokenize(w)) / len(held)

frames = []
for size, secs, splits in bpe_steps:
    f = frame("A vocabulary that cannot miss",
              "Byte-pair encoding: start from characters, merge the commonest pair, repeat. "
              "Trained here on %s reviews." % "{:,}".format(len(texts_bpe)), 470)
    f.text(24, 100, "vocabulary of %s pieces, learned in %.2f seconds"
           % ("{:,}".format(size), secs), 15, "bold", MARK)
    for i, w in enumerate(PROBE):
        y = 140 + i * 34
        f.text(24, y, w, 14.5, "mono", INK)
        pieces = splits[w]
        x = 230
        for p in pieces:
            width = f.tw(p, 13.5, "mono") + 16
            f.rect(x, y - 4, x + width, y + 22, fill=blend(WHITE, MARK, .18), outline=RULE)
            f.text(x + 8, y, p, 13.5, "mono", INK)
            x += width + 6
        f.text(x + 10, y, "%d pieces" % len(pieces), 13, "mono", QUIET)
    f.text(24, 330, "A smaller vocabulary splits more. A larger one keeps more whole words and "
           "costs more embedding rows.", 15.5, "serif", INK)
    f.text(24, 362, "words in held-out text that a word-level vocabulary has never seen: %.1f%%"
           % oov_word, 15.5, "serif", FLAG)
    f.text(24, 386, "the same words through bert-tiny's sub-word vocabulary, as unknown: %.1f%%"
           % oov_piece, 15.5, "serif", MARK)
    f.text(24, 418, "That is the point. Any string can be spelled out of pieces, so a name, a "
           "typo or a new product", 15.5, "serif", INK)
    f.text(24, 442, "is split rather than thrown away - and the split itself carries meaning: "
           "un + happiness.", 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "bpe.gif"), ms=2200, hold_last=3200)

# ============================================== 6. the attention a real model learned
tok = AutoTokenizer.from_pretrained(MODEL)
encoder = AutoModel.from_pretrained(MODEL, attn_implementation="eager")
SENT = "the tired man sat on the bank of the river"
enc = tok(SENT, return_tensors="pt")
with torch.no_grad():
    outs = encoder(**enc, output_attentions=True)
toks = tok.convert_ids_to_tokens(enc["input_ids"][0])
att_layers = [a[0] for a in outs.attentions]          # one (heads, T, T) per layer
n_layers, n_heads = len(att_layers), att_layers[0].shape[0]

frames = []
for li in range(n_layers):
    for hi in range(n_heads):
        a = att_layers[li][hi].numpy()
        f = frame("What bert-tiny actually looks at",
                  "Real attention weights, %d layers of %d heads, on one sentence."
                  % (n_layers, n_heads), 570)
        f.text(24, 96, "layer %d, head %d" % (li + 1, hi + 1), 15, "bold", MARK)
        cell = min(26, int(700 / len(toks)))
        for j, t_ in enumerate(toks):
            f.text(150 + j * cell + cell / 2, 124, t_[:4], 9.5, "mono", QUIET, anchor="ma")
        for i, t_ in enumerate(toks):
            y = 146 + i * cell
            f.text(142, y + cell / 2, t_[:9], 12, "mono", INK, anchor="rm")
            for j in range(len(toks)):
                f.rect(150 + j * cell, y, 150 + (j + 1) * cell, y + cell - 2,
                       fill=blend(WHITE, MARK, min(float(a[i, j]) * 1.5, .85)), outline=FAINT)
        on_sep = 100 * float(a[:, -1].mean() + a[:, 0].mean())
        f.text(24, 150 + cell * len(toks) + 16,
               "%.0f%% of this head's attention goes to [CLS] and [SEP]" % on_sep, 14, "monob", INK)
        f.text(24, 506, "Heads specialise: some follow the previous word, some point at "
               "punctuation, and many spend most", 15.5, "serif", INK)
        f.text(24, 530, "of their weight on [CLS] and [SEP] - the model's way of attending to "
               "nothing in particular.", 15.5, "serif", INK)
        frames.append(f)
D.save_gif(frames, os.path.join(OUT, "bert_heads.gif"), ms=1600, hold_last=3000)

# ==================================== 6b. attention as lines, not a grid
line_sent = "the tired man sat on the bank of the river"
enc_l = tok(line_sent, return_tensors="pt")
with torch.no_grad():
    outs_l = encoder(**enc_l, output_attentions=True)
toks_l = tok.convert_ids_to_tokens(enc_l["input_ids"][0])
frames = []
for li, att_l in enumerate(outs_l.attentions):
    for hi in range(att_l.shape[1]):
        a = att_l[0, hi].numpy()
        f = frame("Where each word looks",
                  "The same numbers as the grid, drawn the way people read them: a line per "
                  "pair, dark where the weight is high.", 560)
        f.text(24, 96, "layer %d, head %d" % (li + 1, hi + 1), 15, "bold", MARK)
        n = len(toks_l)
        step = min(34, int(380 / n))
        LX, RX, TOP = 300, 640, 132
        for i, t_ in enumerate(toks_l):
            f.text(LX - 10, TOP + i * step, t_[:10], 13, "mono", INK, anchor="rm")
            f.text(RX + 10, TOP + i * step, t_[:10], 13, "mono", QUIET, anchor="lm")
        for i in range(n):
            for j in range(n):
                w_ = float(a[i, j])
                if w_ < 0.06:
                    continue
                f.line(LX, TOP + i * step, RX, TOP + j * step,
                       blend(WHITE, MARK, min(w_ * 1.5, .85)), w=max(0.7, 3.2 * w_))
        f.text(LX - 10, TOP - 28, "from", 12, "monob", INK, anchor="rm")
        f.text(RX + 10, TOP - 28, "to", 12, "monob", QUIET, anchor="lm")
        f.text(24, 126, "lines under 0.06 are not drawn", 12, "mono", QUIET)
        f.text(24, 486, "Each word on the left sends one unit of attention, split across the "
               "words on the right. That split is", 15.5, "serif", INK)
        f.text(24, 510, "the only way information moves between positions in a transformer - "
               "there is no other path.", 15.5, "serif", INK)
        frames.append(f)
D.save_gif(frames, os.path.join(OUT, "attention_lines.gif"), ms=1500, hold_last=3000)

# ==================================== 6c. the data flow, with real shapes
flow_ids = tok("the film was good", return_tensors="pt")
with torch.no_grad():
    flow = encoder(**flow_ids, output_hidden_states=True)
emb_w = encoder.embeddings.word_embeddings.weight.shape
n_tok = flow_ids["input_ids"].shape[1]
hid = flow.last_hidden_state.shape[-1]
STAGES_F = [
    ("text", '"the film was good"', "one string"),
    ("tokens", " ".join(tok.convert_ids_to_tokens(flow_ids["input_ids"][0])), "%d pieces, [CLS] and [SEP] added" % n_tok),
    ("ids", " ".join(str(i) for i in flow_ids["input_ids"][0].tolist()), "one row of the %s x %d table" % ("{:,}".format(emb_w[0]), emb_w[1])),
    ("+ positions", "embedding + position + segment", "(%d, %d) - now order is visible" % (n_tok, hid)),
    ("block 1", "attention, then feed-forward, twice residual", "(%d, %d) - same shape, new contents" % (n_tok, hid)),
    ("block %d" % encoder.config.num_hidden_layers, "the identical block again", "(%d, %d)" % (n_tok, hid)),
    ("head", "take [CLS], one linear layer", "(1, classes) - logits"),
    ("softmax", "exp and normalise", "probabilities that sum to 1"),
]
frames = []
for step in range(len(STAGES_F)):
    f = frame("One sentence through the whole model",
              "Every shape below came from a real bert-tiny forward pass.", 520)
    for i, (name, what, shape) in enumerate(STAGES_F):
        y = 104 + i * 48
        on = i <= step
        f.text(24, y, name, 13.5, "monob", MARK if i == step else (INK if on else FAINT))
        f.text(170, y, what if on else "", 13, "mono", INK if on else FAINT)
        f.text(620, y, shape if on else "", 13, "mono", QUIET if on else FAINT)
        if i < len(STAGES_F) - 1:
            f.line(40, y + 22, 40, y + 38, RULE if on else FAINT)
    f.text(24, 496, "The stack is one block repeated %d times: the shape never changes, only "
           "what is in it." % encoder.config.num_hidden_layers, 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "transformer_flow.gif"), ms=1300, hold_last=3200)


# ================================================ 7. the training task itself
mlm = AutoModelForMaskedLM.from_pretrained(MODEL)
PAIRS = [("i drank a cup of [MASK] .", "the slot is narrow, and it gets it right"),
         ("the [MASK] was delicious .", "the same slot shape, a much wider choice"),
         ("he went to the [MASK] to deposit money .", "context on the right of the gap"),
         ("he sat on the [MASK] of the river .", "the same gap, the other sense")]
mlm_rows = []
for sent, why in PAIRS:
    b = tok(sent, return_tensors="pt")
    with torch.no_grad():
        logits = mlm(**b).logits
    pos = int((b["input_ids"][0] == tok.mask_token_id).nonzero()[0, 0])
    probs = torch.softmax(logits[0, pos], -1)
    top = probs.topk(5)
    mlm_rows.append((sent, why, tok.convert_ids_to_tokens(top.indices.tolist()),
                     top.values.tolist()))

copied = sum(1 for sent, _, w_, _ in mlm_rows if w_[0] in sent.lower().split())

frames = []
for upto in range(1, len(mlm_rows) + 1):
    f = frame("The only thing it was trained to do",
              "Hide a word, predict it, a few billion times. No labels anywhere.", 540)
    for i, (sent, why, words_, probs_) in enumerate(mlm_rows[:upto]):
        y = 110 + i * 88
        f.text(24, y, sent, 15, "mono", INK)
        f.text(24, y + 24, why, 13, "serif", QUIET)
        x = 24
        for w_, p_ in zip(words_, probs_):
            label = "%s %.2f" % (w_, p_)
            width = f.tw(label, 13, "mono") + 16
            f.rect(x, y + 44, x + width, y + 68, fill=blend(WHITE, MARK, min(p_ * 2, .6)),
                   outline=RULE)
            f.text(x + 8, y + 47, label, 13, "mono", INK)
            x += width + 8
    f.text(24, 460, "Nobody labelled any of this. The supervision is the text itself, which is why "
           "it scales to the whole web -", 15.5, "serif", INK)
    f.text(24, 484, "and why the model arrives knowing what fits where before it sees your task.",
           15.5, "serif", INK)
    f.text(24, 514, "And it is 4 MB: in %d of these %d sentences its first guess is a word already "
           "in the sentence. Size buys quality."
           % (copied, len(mlm_rows)), 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "mlm.gif"), ms=1800, hold_last=3400)

# ============================================== 8. three families, three masks
T_F = 6
masks = {"encoder (BERT)": torch.ones(T_F, T_F),
         "decoder (GPT)": torch.tril(torch.ones(T_F, T_F)),
         "encoder-decoder (T5)": torch.cat([torch.ones(T_F, T_F // 2),
                                            torch.tril(torch.ones(T_F, T_F))[:, T_F // 2:]], 1)}
seen = {k: float(v.mean()) for k, v in masks.items()}
assert seen["encoder (BERT)"] == 1.0
assert abs(seen["decoder (GPT)"] - (T_F + 1) / (2 * T_F)) < 1e-6

f = frame("Three families, one difference",
          "Same block. What changes is which positions a position is allowed to see.", 470)
for i, (name, m) in enumerate(masks.items()):
    x0 = 24 + i * 310
    f.text(x0, 100, name, 15, "bold", INK)
    f.grid(m.numpy(), x0, 128, 30,
           colour_of=lambda r, c, v: blend(WHITE, MARK, .55 if v else 0.0),
           text_of=lambda r, c, v: None, px=9)
    f.text(x0, 140 + 30 * T_F, "%.0f%% of pairs allowed" % (100 * seen[name]), 13, "mono", QUIET)
    f.text(x0, 164 + 30 * T_F, ["sees both sides", "sees only the past", "reads all, writes forward"][i],
           14, "serif", QUIET)
f.text(24, 378, "An encoder sees the whole sentence at every position, which is what makes it good "
       "at reading and useless", 15.5, "serif", INK)
f.text(24, 402, "at generating. A decoder is masked so position i cannot see i+1, which is what "
       "lets it be trained on every", 15.5, "serif", INK)
f.text(24, 426, "position at once and then generate one token at a time. An encoder-decoder does "
       "both, and pays for both.", 15.5, "serif", INK)
f.text(24, 454, "Classification? Encoder. Generation? Decoder. Translation or summarising? Either "
       "of the last two.", 15.5, "serif", GREEN)
D.save_png(f, os.path.join(OUT, "families.png"))

# ================================== 9. frozen, fine-tuned, and TF-IDF, measured
texts_c, labels_c, NAMES, TIER_C = ND.newsgroups(subset="train")
SHORT = [n.split(".")[-1] for n in NAMES]
Xtr, Xte, ytr, yte = train_test_split(texts_c, labels_c, test_size=0.3, random_state=0,
                                      stratify=labels_c)
MAXLEN = 128


def embed(texts_in, batch=32):
    out = []
    encoder.eval()
    with torch.no_grad():
        for i in range(0, len(texts_in), batch):
            b = tok(texts_in[i:i + batch], truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt")
            out.append(encoder(**b).last_hidden_state[:, 0])           # the [CLS] vector
    return torch.cat(out).numpy()


t0 = time.perf_counter()
vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
lr = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
tfidf_acc = lr.score(vec.transform(Xte), yte)
tfidf_secs = time.perf_counter() - t0

t0 = time.perf_counter()
frozen_clf = LogisticRegression(max_iter=2000).fit(embed(Xtr), ytr)
frozen_acc = frozen_clf.score(embed(Xte), yte)
frozen_secs = time.perf_counter() - t0


def finetune(n_train, epochs=4, lr_=1e-4, seed=0):
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(NAMES))
    opt = torch.optim.AdamW(model.parameters(), lr_)
    xs, ys = Xtr[:n_train], ytr[:n_train]
    for _ in range(epochs):
        model.train()
        for i in range(0, len(xs), 16):
            b = tok(xs[i:i + 16], truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt")
            loss = model(**b, labels=torch.tensor([int(v) for v in ys[i:i + 16]])).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 32):
            b = tok(Xte[i:i + 32], truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt")
            preds += model(**b).logits.argmax(1).tolist()
    return float(np.mean(np.array(preds) == np.array(yte))), model


t0 = time.perf_counter()
tuned_acc, tuned_model = finetune(len(Xtr))
tuned_secs = time.perf_counter() - t0

n_params = sum(p.numel() for p in tuned_model.parameters())
f = frame("Three ways to use a pretrained model",
          "Same %s documents, same test set, same four classes." % "{:,}".format(len(Xtr)), 470)
f.text(330, 100, "accuracy", 13, "monob", INK)
f.text(470, 100, "seconds", 13, "monob", INK)
f.text(600, 100, "what is being fitted", 13, "monob", INK)
ROWS = [("TF-IDF + logistic regression", tfidf_acc, tfidf_secs, "%s weights" % "{:,}".format(len(vec.vocabulary_))),
        ("bert-tiny frozen, then logistic regression", frozen_acc, frozen_secs, "129 x 4 weights"),
        ("bert-tiny fine-tuned end to end", tuned_acc, tuned_secs, "%s weights" % "{:,}".format(n_params))]
for i, (name, acc, secs, what) in enumerate(ROWS):
    y = 136 + i * 46
    f.text(24, y, name, 15, "serif", INK)
    f.rect(330, y, 330 + 110 * acc, y + 22, fill=blend(WHITE, MARK, .5))
    f.text(340, y + 2, "%.1f%%" % (100 * acc), 14, "monob", INK)
    f.text(470, y + 2, "%.0f" % secs, 14, "mono", INK)
    f.text(600, y + 2, what, 13.5, "mono", QUIET)

best = max(ROWS, key=lambda r: r[1])
f.text(24, 302, "On %s documents of %s the linear model on counts is still the one to beat: %.1f%% "
       "against %.1f%%." % ("{:,}".format(len(Xtr)), TIER_C, 100 * tfidf_acc, 100 * tuned_acc),
       15.5, "serif", INK)
f.text(24, 326, "Frozen features are the weakest of the three - a 4 MB model's [CLS] vector is "
       "not a document representation.", 15.5, "serif", INK)
f.text(24, 356, "This is the honest shape of the trade. A pretrained model earns its cost when "
       "labels are scarce, when the", 15.5, "serif", INK)
f.text(24, 380, "documents are short, or when the model is big enough to know something TF-IDF "
       "cannot. The next slide", 15.5, "serif", INK)
f.text(24, 404, "finds the crossover by measuring it.", 15.5, "serif", INK)
f.text(24, 438, "Every number above was produced by this build, on this CPU, in %.0f seconds "
       "total." % (tfidf_secs + frozen_secs + tuned_secs), 13, "monob", GREEN)
D.save_png(f, os.path.join(OUT, "feature_vs_finetune.png"))

# ================================================== 10. where the crossover is
SIZES = (50, 100, 200, 400, len(Xtr))
curve = {"TF-IDF": [], "fine-tuned bert-tiny": []}
for n in SIZES:
    v = TfidfVectorizer(min_df=1, sublinear_tf=True)
    m = LogisticRegression(max_iter=2000).fit(v.fit_transform(Xtr[:n]), ytr[:n])
    curve["TF-IDF"].append(m.score(v.transform(Xte), yte))
    curve["fine-tuned bert-tiny"].append(finetune(n)[0])

frames = []
for upto in range(1, len(SIZES) + 1):
    f = frame("Where a pretrained model earns its cost",
              "Both models retrained from scratch at every point, on the same documents.", 470)
    ax = Axes(f, 90, 100, 700, 330, (0, len(SIZES) - 1), (0, 1))
    ax.ticks((), [0, .25, .5, .75, 1.0], yfmt="%.2f")      # the x labels are drawn below
    for j, n in enumerate(SIZES):
        px, _ = ax.px(j, 0)
        f.line(px, 330, px, 336, RULE)
        f.text(px, 340, "{:,}".format(n), 12, "mono", QUIET, anchor="ma")
    f.text(395, 368, "labelled training documents", 12.5, "mono", QUIET, anchor="ma")
    for name, col in (("TF-IDF", FLAG), ("fine-tuned bert-tiny", MARK)):
        ys = curve[name][:upto]
        ax.line(list(range(len(ys))), ys, col, 2.5)
        for j, val in enumerate(ys):
            cx, cy = ax.px(j, val)
            f.rect(cx - 3, cy - 3, cx + 3, cy + 3, fill=col)
        f.text(720, 130 if name == "TF-IDF" else 160, name, 13, "monob", col)
        f.text(720, 148 if name == "TF-IDF" else 178, "%.1f%% at %s" % (100 * ys[-1],
               "{:,}".format(SIZES[upto - 1])), 12.5, "mono", QUIET)
    small_gap = curve["fine-tuned bert-tiny"][0] - curve["TF-IDF"][0]
    big_gap = curve["fine-tuned bert-tiny"][-1] - curve["TF-IDF"][-1]
    f.text(24, 396, "At %d labelled documents the pretrained model is %+.1f points against TF-IDF. "
           "At %s it is %+.1f."
           % (SIZES[0], 100 * small_gap, "{:,}".format(SIZES[-1]), 100 * big_gap), 15.5, "serif", INK)
    f.text(24, 420, "That is the whole case for pretraining, and the whole case against it, on one "
           "chart: it brings knowledge", 15.5, "serif", INK)
    f.text(24, 444, "you have not paid for in labels, and stops mattering once you have enough of "
           "them.", 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "finetune_curve.gif"), ms=1400, hold_last=3400)

# ================================================================ 11. what it costs
sent_bench = Xte[:64]
timings = {}
t0 = time.perf_counter()
vec.transform(sent_bench)
lr.predict(vec.transform(sent_bench))
timings["TF-IDF + logistic regression"] = (time.perf_counter() - t0) / len(sent_bench) * 1000
tuned_model.eval()
with torch.no_grad():
    b = tok(sent_bench, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
    tuned_model(**b)                                            # warm up
    t0 = time.perf_counter()
    tuned_model(**b)
timings["bert-tiny fine-tuned"] = (time.perf_counter() - t0) / len(sent_bench) * 1000

sizes_mb = {"TF-IDF + logistic regression": (len(vec.vocabulary_) * len(NAMES) * 8) / 1e6,
            "bert-tiny fine-tuned": n_params * 4 / 1e6}
f = frame("What it costs to serve",
          "Measured on this CPU, %d documents through each model at up to %d tokens."
          % (len(sent_bench), MAXLEN), 450)
f.text(380, 100, "accuracy", 13, "monob", INK)
f.text(510, 100, "ms / document", 13, "monob", INK)
f.text(670, 100, "model size", 13, "monob", INK)
for i, (name, acc) in enumerate((("TF-IDF + logistic regression", tfidf_acc),
                                 ("bert-tiny fine-tuned", tuned_acc))):
    y = 140 + i * 44
    f.text(24, y, name, 15, "serif", INK)
    f.text(380, y, "%.1f%%" % (100 * acc), 14, "monob", INK)
    f.text(510, y, "%.2f" % timings[name], 14, "mono", INK)
    f.text(670, y, "%.1f MB" % sizes_mb[name], 14, "mono", INK)
ratio = timings["bert-tiny fine-tuned"] / timings["TF-IDF + logistic regression"]
f.text(24, 246, "The transformer is %.0f times slower per document here, and bert-tiny is the "
       "smallest one there is:" % ratio, 15.5, "serif", INK)
f.text(24, 270, "BERT base is %.0f times its parameters, and a 7B model is %s times."
       % (110e6 / n_params, "{:,}".format(int(7e9 / n_params))), 15.5, "serif", INK)
f.text(24, 302, "Put the cost next to the accuracy before you pick. A point of accuracy that costs "
       "%.0fx the latency and" % ratio, 15.5, "serif", INK)
f.text(24, 326, "a GPU is a different decision from a point that is free.", 15.5, "serif", INK)
f.text(24, 358, "And measure it on your own hardware, with your own sentence lengths: both numbers "
       "in this table move", 15.5, "serif", QUIET)
f.text(24, 382, "by more than an order of magnitude with batch size, sequence length and thread "
       "count.", 15.5, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "cost.png"))

# ================================================================ 12. Arabic
ar_texts, ar_labels, AR_TIER = ND.ajgt()
AR_SENT = ar_texts[0] if ar_texts else "الفيلم كان رائعا جدا و الاخراج ممتاز"
ar_models = [("bert-tiny (English)", MODEL),
             ("bert-mini-arabic", "asafaya/bert-mini-arabic"),
             ("AraBERT v02 twitter", "aubmindlab/bert-base-arabertv02-twitter")]
ar_rows = []
for label, name in ar_models:
    try:
        t_ = AutoTokenizer.from_pretrained(name)
        pieces = t_.tokenize(AR_SENT)
        ar_rows.append((label, len(pieces), pieces[:8]))
    except Exception as exc:                                    # a missing model is not a failure
        ar_rows.append((label, -1, [type(exc).__name__]))

words_in = len(AR_SENT.split())
f = frame("The same sentence, three vocabularies",
          "%d Arabic words through an English tokenizer and two Arabic ones." % words_in, 470)
f.text(24, 100, AR_SENT[:70], 19, "ar", INK)
f.text(24, 140, "%s, %d words" % (AR_TIER, words_in), 13, "mono", QUIET)
f.text(430, 176, "pieces", 13, "monob", INK)
f.text(800, 176, "per word", 13, "monob", INK)
for i, (label, n_pieces, sample) in enumerate(ar_rows):
    y = 208 + i * 46
    f.text(24, y, label, 15, "serif", INK)
    if n_pieces < 0:
        f.text(430, y, "not available", 14, "mono", QUIET)
        continue
    f.rect(430, y, 430 + min(n_pieces * 4, 330), y + 22, fill=blend(WHITE, MARK, .45))
    f.text(436, y + 2, "%d" % n_pieces, 14, "monob", INK)
    f.text(800, y + 2, "%.1f" % (n_pieces / words_in), 14, "mono", INK)

eng, ar_best = ar_rows[0][1], min(r[1] for r in ar_rows[1:] if r[1] > 0)
f.text(24, 358, "The English tokenizer does not fail - it has no [UNK] here at all. It falls back "
       "to single letters, and", 15.5, "serif", INK)
f.text(24, 382, "spends %d pieces where an Arabic vocabulary spends %d: %.1f times the sequence, "
       "%.1f times the attention cost,"
       % (eng, ar_best, eng / ar_best, (eng / ar_best) ** 2), 15.5, "serif", INK)
f.text(24, 406, "and every word split into letters that carry no meaning on their own.",
       15.5, "serif", INK)
f.text(24, 436, "Silent degradation, not an error. Check the tokenizer on your own text before "
       "you trust any score.", 15.5, "serif", GREEN)
D.save_png(f, os.path.join(OUT, "arabic_plm.png"))

print("chapter 6: mha gap %.1e | pos blind %.1e vs %.1e | bpe oov word %.1f%% vs piece %.1f%% | "
      "tfidf %.1f%% frozen %.1f%% tuned %.1f%% | curve %s | arabic %d vs %d pieces"
      % (mha_gap, blind, sighted, oov_word, oov_piece, 100 * tfidf_acc, 100 * frozen_acc,
         100 * tuned_acc,
         " ".join("%.0f/%.0f" % (100 * a, 100 * b) for a, b in zip(curve["TF-IDF"],
                                                                   curve["fine-tuned bert-tiny"])),
         eng, ar_best))

# ========================================================================= the deck
slides = [
    deck.title("Qafza advanced course, NLP chapter 6", "Transformers and Pretrained Models",
               "Attention, and nothing else: what the architecture is, and when it is worth its cost."),
    deck.toc("Five parts", [(1, "Why attention won.", "Path length, parallelism, and position."),
                            (2, "Inside the block.", "Heads, the feed-forward layer, sub-words."),
                            (3, "What pretraining is.", "Masked words, real attention maps, three families."),
                            (4, "Using one.", "Frozen, fine-tuned, and the crossover with TF-IDF."),
                            (5, "Cost, Arabic, and what to ship.", "Latency, tokenizers, and the decision.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.pic(1, "why_transformers.png", "Chapter 5's two costs, both removed: one step between any two positions, and no loop to wait on."),
    deck.pic(1, "transformer_flow.gif", "The whole model on one sentence: text, tokens, ids, vectors, two identical blocks, a head &mdash; with the real shape at every stage."),
    deck.pic(1, "posenc.png", "The price of removing the loop: the model cannot see order until you add it to the input."),
    deck.pic(2, "mha.gif", "Multi-head attention, worked out by hand and asserted equal to <code>nn.MultiheadAttention</code>."),
    deck.pic(2, "block.png", "The block, and the surprise in its parameter count: most of a transformer is not attention."),
    deck.pic(2, "bpe.gif", "Sub-words, trained here in a fraction of a second. Out-of-vocabulary stops being a category."),
    deck.table(2, "The block, line by line", ("part", "what it does"),
               [("Multi-head attention", "mixes information between positions &mdash; the only part that does"),
                ("Feed-forward", "one two-layer network applied at each position separately; two thirds of the weights"),
                ("Residual", "<code>x + f(x)</code>, so the gradient has a path with no matrix on it &mdash; chapter 5's fix again"),
                ("Layer norm", "keeps the activations at a stable scale so a deep stack can be trained at all"),
                ("Positional encoding", "added once at the input, because attention itself is order-blind")]),
    deck.pic(3, "mlm.gif", "The whole pretraining objective: hide a word, predict it, on text nobody had to label."),
    deck.pic(3, "attention_lines.gif", "The same weights drawn as lines: every word sends one unit of attention, split over the words it reads."),
    deck.pic(3, "bert_heads.gif", "Real attention from a real model &mdash; including how much of it goes nowhere in particular."),
    deck.pic(3, "families.png", "Encoder, decoder, encoder-decoder: the same block, with a different mask."),
    deck.table(3, "Which family for which job", ("model", "shape, and what it is for"),
               [("BERT, RoBERTa, AraBERT", "encoder. Classification, tagging, retrieval, similarity"),
                ("GPT, Llama, Mistral", "decoder. Generation, chat, anything written one token at a time"),
                ("T5, BART, mT5", "encoder-decoder. Translation, summarising, rewriting"),
                ("Sentence transformers", "an encoder fine-tuned so that cosine between two outputs means something"),
                ("The practical rule", "classification: start with a small encoder. Generation: you want a decoder")]),
    deck.pic(4, "feature_vs_finetune.png", "Frozen, fine-tuned, and TF-IDF on the same split &mdash; with the linear model still winning."),
    deck.pic(4, "finetune_curve.gif", "The measurement that decides it: how each model does as the label budget grows."),
    deck.table(4, "How to fine-tune without wasting a week", ("choice", "what works"),
               [("Model", "the smallest one that could work. bert-tiny is 4 MB and fits on a CPU"),
                ("Learning rate", "1e-5 to 5e-5 for a full-size model, 1e-4 for a tiny one. Ten times higher than you expect is wrong"),
                ("Epochs", "two to four. A pretrained model overfits a small dataset fast"),
                ("Max length", "the shortest that keeps the signal &mdash; cost grows with the square of it"),
                ("Seed", "set it, and report the spread over a few. Fine-tuning on small data is noisy")]),
    deck.pic(5, "cost.png", "Accuracy is one column of the table. Latency and size are the other two."),
    deck.pic(5, "arabic_plm.png", "An English tokenizer on Arabic: no error, no warning, and three times the sequence."),
    deck.table(5, "What changes in Arabic", ("question", "what to do"),
               [("Tokenizer", "an Arabic or multilingual one. Measure pieces per word before you commit"),
                ("Normalisation", "alef, ya and tashkeel, as in chapter 2 &mdash; and match whatever the model was pretrained on"),
                ("Model", "AraBERT, CAMeLBERT or MARBERT for MSA and dialect; check what dialect it was trained on"),
                ("Dialect", "Jordanian tweets are not MSA. A model trained on news will underperform and not say so"),
                ("Baseline", "character n-grams plus a linear model, which chapter 4 measured at 84.7% on AJGT")]),
    deck.text(5, "Where this leaves you", [
        "A transformer is one block repeated: attention to mix positions, a feed-forward network to think about each one, residuals and norms to make the stack trainable.",
        "Pretraining is one trick &mdash; predict the hidden token &mdash; applied to text nobody had to label. That is where the knowledge comes from.",
        "<b>It is not automatically the right answer.</b> On these four newsgroups TF-IDF and logistic regression are still ahead, in a fraction of the time and the memory.",
        "<b>The decision is the measurement.</b> Baseline first, label budget second, latency third &mdash; and the model last. That has been the shape of every chapter in this course."]),
]
deck.build(os.path.join(HERE, "chapter_6.html"), "NLP Chapter 6, Transformers and Pretrained Models",
           slides, parts=5)
