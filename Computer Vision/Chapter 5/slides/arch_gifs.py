"""The animations for chapter 5's architecture slides.

One function per GIF, each called from build.py. Everything on screen is computed
here — the parameter counts, the gradient walk, the pooling comparison — so a figure
cannot drift away from what the numbers actually say.
"""
import math
import os

import numpy as np
import cv2

import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN

W = 960


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def frame(title, say, h=460):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    f.text(24, 56, say, 15.5, "serif", QUIET)
    return f


def box(f, x, y, w, h, label, sub="", fill=WHITE, on=True, px=14):
    """A labelled block. Dim it when it has not been reached yet."""
    edge = RULE if on else FAINT
    f.rect(x, y, x + w, y + h, fill=fill if on else FIELD, outline=edge, r=3)
    f.text(x + w / 2, y + (h / 2 - 16 if sub else h / 2 - 8), label, px, "bold" if on else "serif",
           INK if on else RULE, anchor="ma")
    if sub:
        f.text(x + w / 2, y + h / 2 + 6, sub, 11.5, "mono", QUIET if on else RULE, anchor="ma")


# ----------------------------------------------------------------- pooling
def maxpool(a, k=2):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).max(axis=(1, 3))


def gif_invariance(out):
    """The source deck's A/B/C demo: shift the digit, watch pooling absorb it."""
    base = np.zeros((32, 32), np.uint8)
    cv2.putText(base, "5", (4, 27), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2, cv2.LINE_8)
    ref = [base, maxpool(base), maxpool(maxpool(base))]
    TITLES = ["the picture", "after one 2 x 2 max pool", "after two"]
    SHIFT_IS = ["1 pixel wide", "half a cell", "a quarter of a cell"]
    frames = []
    for shift in range(0, 4):
        img = np.roll(base, shift, axis=1)
        stack = [img, maxpool(img), maxpool(maxpool(img))]
        f = frame("Why pooling buys a little translation invariance",
                  "The same digit, slid %d pixel%s to the right \u2014 the A, B, C of the source deck."
                  % (shift, "" if shift == 1 else "s"), 500)
        for k, (a, r) in enumerate(zip(stack, ref)):
            x = 24 + k * 300
            f.image(a, x, 100, 200, 200, nearest=True)
            f.text(x, 82, TITLES[k], 13, "monob", MARK)
            changed = int((a != r).sum())
            f.text(x, 320, "%d x %d, %d numbers" % (a.shape[0], a.shape[1], a.size), 12.5, "mono", QUIET)
            f.text(x, 344, "%d changed" % changed, 15, "monob", GREEN if changed == 0 else (MARK if k else FLAG))
            f.text(x, 368, ("the shift is now " + SHIFT_IS[k]) if shift else "nothing has moved yet",
                   12.5, "mono", QUIET)
        f.text(24, 412, "Max pooling keeps the largest value in each block, so a shift smaller than the block leaves that value alone.",
               15.5, "serif", INK)
        f.text(24, 438, "Two poolings later the same shift is a quarter of a cell, and what reaches the classifier barely moves.",
               15.5, "serif", INK)
        f.text(24, 470, "A little invariance, not total: slide it far enough and the answer does change.", 15.5, "serif", QUIET)
        frames.append(f)
    return D.save_gif(frames, os.path.join(out, "invar_shift.gif"), ms=1500, hold_last=2600)


# --------------------------------------------------------------- inception
def gif_inception(out):
    """GoogLeNet's module, branch by branch, with the 1x1 saving computed."""
    IN_D, SIZE = 192, 28
    BR = [("1 x 1 conv", [(1, 64)], 64, MARK),
          ("1 x 1 then 3 x 3", [(1, 96), (3, 128)], 128, MARK),
          ("1 x 1 then 5 x 5", [(1, 16), (5, 32)], 32, MARK),
          ("3 x 3 max pool then 1 x 1", [(0, 0), (1, 32)], 32, GREEN)]

    def weights(steps):
        n, prev = 0, IN_D
        for k, maps in steps:
            if k:
                n += (k * k * prev + 1) * maps
                prev = maps
        return n

    costs = [weights(s) for _, s, _, _ in BR]
    naive_5 = (5 * 5 * IN_D + 1) * 32                      # 5 x 5 straight off 192 maps
    reduced_5 = costs[2]
    frames = []
    for step in range(len(BR) + 2):
        f = frame("The inception module: four window sizes at once, cheaply",
                  "One input of %d maps goes to every branch; their outputs are glued together along depth." % IN_D, 516)
        f.rect(24, 400, 936, 440, fill=FAINT, outline=RULE, r=3)
        f.text(480, 412, "the same input:  %d x %d x %d" % (SIZE, SIZE, IN_D), 14, "monob", INK, anchor="ma")
        total = 0
        for k, (name, steps, depth, col) in enumerate(BR):
            on = step > k
            x = 24 + k * 230
            if on:
                total += costs[k]
            for j, (ks, maps) in enumerate(steps):
                y = 320 - j * 84
                label = "max pool 3 x 3" if ks == 0 else "%d x %d conv" % (ks, ks)
                sub = "no weights" if ks == 0 else "%d maps, %s weights" % (maps, "{:,}".format((ks * ks * (IN_D if j == 0 else steps[0][1]) + 1) * maps))
                box(f, x, y, 206, 62, label, sub, fill=blend(WHITE, col, .10), on=on)
                if on:
                    f.arrow(x + 103, y + 76 if j == 0 else y + 76, x + 103, y + 66)
            f.text(x + 103, 150, name, 13, "monob", col if on else RULE, anchor="ma")
        cat_on = step > len(BR)
        box(f, 24, 88, 912, 58, "concatenate along depth", "%d + %d + %d + %d = %d maps out" % (64, 128, 32, 32, 256),
            fill=blend(WHITE, MARK, .16), on=cat_on)
        f.text(24, 470, "weights so far: %s" % "{:,}".format(total), 15, "monob", INK)
        if cat_on:
            f.text(300, 458, "The 1 x 1 layers are the trick. A 5 x 5 straight off %d maps costs %s weights;"
                   % (IN_D, "{:,}".format(naive_5)), 15, "serif", INK)
            f.text(300, 482, "through a 1 x 1 down to 16 first it costs %s — %.0f times less, same window."
                   % ("{:,}".format(reduced_5), naive_5 / reduced_5), 15, "serif", INK)
        frames.append(f)
    return D.save_gif(frames, os.path.join(out, "inception.gif"), ms=1200, hold_last=2600)


# ---------------------------------------------------------------- residual
def gif_residual(out):
    """Walk one gradient back through 24 layers, with and without the skip wire."""
    N = 24
    rng = np.random.default_rng(5)
    w = rng.normal(0.0, 0.55, N)            # each layer's own factor, drawn once
    plain, res = [1.0], [1.0]
    for k in range(N):
        plain.append(plain[-1] * abs(w[k]))         # a plain stack multiplies
        res.append(res[-1] * abs(1 + w[k]))         # a skip adds 1 to the path
    frames = []
    for step in range(0, N + 1, 2):
        f = frame("Why a skip connection lets you go deeper",
                  "The gradient starts at 1 at the output and is passed back layer by layer.", 496)
        f.text(24, 92, "plain stack:     g  →  g x w", 14, "monob", FLAG)
        f.text(24, 116, "residual unit:  g  →  g x (1 + w)", 14, "monob", MARK)
        f.text(24, 140, "same w each time, drawn once from a fixed seed", 12.5, "mono", QUIET)
        X0, X1, YT, YB = 330, 930, 176, 372
        f.line(X0, YB, X1, YB, RULE)
        f.line(X0, YT, X0, YB, RULE)
        for e in (0, -2, -4, -6, -8):
            y = YB - (e + 8) / 8 * (YB - YT)
            f.line(X0 - 4, y, X1, y, FAINT)
            f.text(X0 - 8, y, "1e%d" % e if e else "1", 11.5, "mono", QUIET, anchor="rm")

        def place(k, v):
            y = YB - (max(math.log10(max(v, 1e-9)), -8) + 8) / 8 * (YB - YT)
            return X0 + k / N * (X1 - X0), y

        for series, col in ((plain, FLAG), (res, MARK)):
            pts = [place(k, series[k]) for k in range(step + 1)]
            if len(pts) > 1:
                f.poly(pts, fill=col, w=2)
            if pts:
                f.dot(pts[-1][0], pts[-1][1], 4, col)
        f.text(X0, 392, "layers walked back: %d of %d" % (step, N), 13, "monob", INK)
        f.text(24, 200, "after %d layers" % step, 14, "bold", INK)
        f.text(24, 226, "plain      %s" % fmt(plain[step]), 14, "monob", FLAG)
        f.text(24, 250, "residual  %s" % fmt(res[step]), 14, "monob", MARK)
        f.text(24, 300, "A product of small numbers collapses.", 15, "serif", QUIET)
        f.text(24, 324, "Every residual factor is 1 + something,", 15, "serif", QUIET)
        f.text(24, 348, "so the identity path always carries 1.", 15, "serif", QUIET)
        f.text(24, 428, "At layer %d the plain stack has %s of the gradient left, the residual path %s — %.0f orders of magnitude more."
               % (N, fmt(plain[N]), fmt(res[N]), math.log10(res[N] / plain[N])), 15.5, "serif", INK)
        f.text(24, 452, "Both still fade here; the point is the rate. That is what let ResNet train 152 layers.", 15.5, "serif", QUIET)
        frames.append(f)
    return D.save_gif(frames, os.path.join(out, "residual_grad.gif"), ms=420, hold_last=2600)


def fmt(v):
    return "%.2f" % v if 0.01 <= v < 1000 else "%.1e" % v


# --------------------------------------------------------------- separable
def gif_separable(out):
    """Xception's split, with both weight counts counted as they are built."""
    CIN, COUT, K = 128, 256, 3
    regular = (K * K * CIN + 1) * COUT
    depthwise = (K * K + 1) * CIN
    pointwise = (CIN + 1) * COUT
    frames = []
    STAGES = ["regular", "depthwise", "pointwise", "compare"]
    for stage in STAGES:
        f = frame("Separable convolution: space first, then depth",
                  "The same input of %d maps, the same %d maps out, in one step or two." % (CIN, COUT), 508)
        # a regular convolution, on top
        on = stage == "regular" or stage == "compare"
        f.text(24, 96, "a regular convolution", 15, "bold", INK if on else RULE)
        for j in range(5):
            f.rect(30 + j * 7, 124 + j * 5, 96 + j * 7, 190 + j * 5, fill=WHITE if on else FIELD, outline=RULE if on else FAINT)
        box(f, 190, 132, 300, 56, "one %d x %d x %d filter" % (K, K, CIN), "space and depth in one go",
            fill=blend(WHITE, FLAG, .10), on=on)
        box(f, 560, 132, 150, 56, "1 map out", "", fill=WHITE, on=on)
        f.text(730, 152, "x %d filters" % COUT, 14, "monob", FLAG if on else RULE)
        f.text(730, 174, "%s weights" % "{:,}".format(regular), 13, "mono", INK if on else RULE)
        # the separable pair, below
        d_on = stage in ("depthwise", "pointwise", "compare")
        p_on = stage in ("pointwise", "compare")
        f.text(24, 224, "a separable convolution", 15, "bold", INK if d_on else RULE)
        for j in range(5):
            f.rect(30 + j * 7, 252 + j * 5, 96 + j * 7, 318 + j * 5, fill=WHITE if d_on else FIELD, outline=RULE if d_on else FAINT)
        box(f, 190, 260, 300, 56, "one %d x %d per channel" % (K, K), "space only, %d of them" % CIN,
            fill=blend(WHITE, MARK, .10), on=d_on)
        box(f, 530, 260, 260, 56, "1 x 1 over the channels", "depth only, %d of them" % COUT,
            fill=blend(WHITE, MARK, .10), on=p_on)
        box(f, 820, 260, 116, 56, "%d maps" % COUT, "", fill=WHITE, on=p_on)
        f.text(190, 330, "%s weights" % "{:,}".format(depthwise), 13, "mono", INK if d_on else RULE)
        f.text(530, 330, "%s weights" % "{:,}".format(pointwise), 13, "mono", INK if p_on else RULE)
        # the chart is present from the first frame and fills in with the diagram above it
        sep = depthwise + pointwise
        assert regular > sep, "the separable pair should be the cheaper one"
        BX, BW, BH = 24, 660, 22                          # one scale for both bars
        f.text(BX, 358, "where the weights go", 13, "monob", INK)
        f.rect(BX, 378, BX + BW, 378 + BH, outline=FAINT, w=1)
        f.rect(BX, 412, BX + BW, 412 + BH, outline=FAINT, w=1)
        if on:
            f.rect(BX, 378, BX + BW, 378 + BH, fill=blend(WHITE, FLAG, .55))
            f.text(BX + 10, 380, "one filter, space and depth together", 12.5, "mono", INK)
            f.text(BX + BW + 12, 380, "{:,}".format(regular), 13.5, "monob", FLAG)
        w_d = BW * depthwise / regular
        w_p = BW * pointwise / regular
        if d_on:
            f.rect(BX, 412, BX + w_d, 412 + BH, fill=blend(WHITE, MARK, .75))
        if p_on:
            f.rect(BX + w_d + 2, 412, BX + w_d + 2 + w_p, 412 + BH, fill=blend(WHITE, MARK, .40))
            f.text(BX + w_d + 2 + w_p + 10, 414, "3 x 3 per channel %s  +  1 x 1 across channels %s"
                   % ("{:,}".format(depthwise), "{:,}".format(pointwise)), 12.5, "mono", QUIET)
            f.text(BX + BW + 12, 414, "{:,}".format(sep), 13.5, "monob", MARK)

        if stage == "compare":
            f.text(24, 452, "Same input, same %d maps out, and %.1f times fewer weights - the 1 x 1 "
                   "carries %.0f%% of what is left." % (COUT, regular / sep, 100 * pointwise / sep),
                   15.5, "serif", INK)
            f.text(24, 476, "A filter that mixes space and depth at once is doing two jobs with one "
                   "set of numbers, and Xception scores better without it.", 15.5, "serif", QUIET)
        frames.append(f)
    return D.save_gif(frames, os.path.join(out, "separable.gif"), ms=1500, hold_last=3000)


# ------------------------------------------------------------------- senet
def gif_se(out, maps, names):
    """Squeeze, excite, recalibrate — on real feature maps."""
    squeeze = np.array([m.mean() for m in maps])
    rel = (squeeze - squeeze.mean()) / (squeeze.std() + 1e-9)
    weights = 1 / (1 + np.exp(-1.4 * rel))               # what a trained block might return
    frames = []
    for stage in range(4):
        f = frame("Squeeze and excitation: turning the unhelpful maps down",
                  "A side network reads only how strongly each map answered — never where — and rescales them.", 478)
        for k, m in enumerate(maps):
            y = 96 + k * 58
            f.image(m, 24, y, 74, 50)
            f.text(106, y + 16, names[k], 12.5, "mono", QUIET)
            if stage >= 1:
                f.text(300, y + 16, "%.0f" % squeeze[k], 13, "monob", MARK, anchor="ra")
            if stage >= 2:
                bar = 150 * weights[k]
                f.rect(430, y + 12, 430 + bar, y + 34, fill=blend(WHITE, MARK, .55), outline=None)
                f.text(590, y + 16, "%.2f" % weights[k], 13, "monob", INK)
            if stage >= 3:
                scaled = np.clip(m * weights[k], 0, 255).astype(np.uint8)
                f.image(scaled, 650, y, 74, 50)
        f.text(24, 76, "feature maps", 13, "monob", INK)
        if stage >= 1:
            f.text(246, 76, "squeeze", 13, "monob", MARK)
        if stage >= 2:
            f.text(410, 76, "excite: two dense layers", 13, "monob", MARK)
        if stage >= 3:
            f.text(650, 76, "recalibrated", 13, "monob", GREEN)
        f.text(24, 448, ["six real feature maps: the same coins through six line detectors.",
                         "squeeze: global average pooling gives one number per map — how much it fired anywhere.",
                         "excite: two small dense layers turn those into one weight per map, between 0 and 1.",
                         "every map is multiplied by its weight. The useful ones stay, the rest fade away."][stage],
               15.5, "serif", INK)
        frames.append(f)
    return D.save_gif(frames, os.path.join(out, "se.gif"), ms=1600, hold_last=3000)
