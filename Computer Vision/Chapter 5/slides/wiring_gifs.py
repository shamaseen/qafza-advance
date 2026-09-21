"""Two figures about wiring: which unit is connected to which, and through which weight.

  receptive.gif    a dense layer against a convolution - every connection drawn, counted,
                   and coloured by the weight it uses - then three layers stacked, with one
                   top unit's receptive field traced down through the real edge list
  separable.gif    a regular convolution against depthwise + pointwise, drawn at the level
                   of channels, on the real R, G and B planes of a photograph

Every count on these slides is taken from the edges that were drawn, and the receptive
field is found by walking those edges, then checked against 1 + L * (k - 1).
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C5 = os.path.dirname(HERE)
CV = os.path.dirname(C5)
sys.path.insert(0, os.path.join(CV, "slides_kit"))

import cv2
import numpy as np

import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN

W = 960
WEIGHT_COLOURS = [(42, 120, 214), (200, 57, 63), (47, 143, 82)]     # w1, w2, w3


def frame(title, say=None, h=500):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    if say:
        f.text(24, 56, say, 15.5, "serif", QUIET)
    return f


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


# ================================================================ 1. receptive field
def conv_edges(n_in, k):
    """Valid convolution: output i reads inputs i..i+k-1 through weight (j - i)."""
    return [(i, j, j - i) for i in range(n_in - k + 1) for j in range(i, i + k)]


def trace(layers_edges, top):
    """Walk down from one unit at the top and collect everything it depends on."""
    reach = {top}
    for edges in reversed(layers_edges):
        reach = {j for (i, j, _) in edges if i in reach}
    return reach


def gif_receptive(out):
    K = 3
    frames = []

    def units(f, n, y, label, lit=(), col=MARK, cell=38, gap=10):
        xs = [(W - (n * cell + (n - 1) * gap)) / 2 + i * (cell + gap) for i in range(n)]
        for i, x in enumerate(xs):
            on = i in lit
            f.rect(x, y, x + cell, y + 30, fill=blend(WHITE, col, .32) if on else WHITE,
                   outline=col if on else RULE, w=1.6 if on else 1, r=4)
        f.text(xs[0] - 16, y + 15, label, 14, "serif", QUIET, anchor="rm")
        return [x + cell / 2 for x in xs]

    # ---- frame 1: a dense layer, every connection drawn
    N = 7
    dense = [(i, j) for i in range(N) for j in range(N)]
    f = frame("Dense against convolution: count the wires",
              "Seven inputs, one layer above. Every line is a connection, and in a dense layer "
              "every connection has its own weight.", 520)
    top = units(f, N, 150, "dense layer")
    bot = units(f, N, 330, "input")
    for i, j in dense:
        f.line(bot[j], 330, top[i], 180, blend(WHITE, QUIET, .45), 1.0)
    f.text(24, 404, "%d outputs x %d inputs = %d connections, and %d different weights to learn."
           % (N, N, len(dense), len(dense)), 16, "serif", INK)
    f.text(24, 432, "On a 100 x 100 photograph that is 10,000 inputs per unit. This is the "
           "layer that cannot afford a picture.", 15.5, "serif", QUIET)
    frames.append(f)

    # ---- frame 2: a convolution, the same seven inputs
    edges = conv_edges(N, K)
    n_out = N - K + 1
    assert len(edges) == n_out * K
    f = frame("Dense against convolution: count the wires",
              "The same seven inputs through a 3-wide convolution. The colour of a line is "
              "the weight it uses.", 520)
    top = units(f, n_out, 150, "convolution")
    bot = units(f, N, 330, "input")
    for i, j, w in edges:
        f.line(bot[j], 330, top[i], 180, WEIGHT_COLOURS[w], 1.8)
    for w, col in enumerate(WEIGHT_COLOURS):
        f.rect(700 + w * 76, 106, 716 + w * 76, 118, fill=col)
        f.text(722 + w * 76, 104, "w%d" % (w + 1), 13, "monob", INK)
    weights_used = len({w for _, _, w in edges})
    f.text(24, 404, "%d connections - each output reads only its own three inputs - but only "
           "%d different weights: the same three" % (len(edges), weights_used), 16, "serif", INK)
    f.text(24, 430, "are reused at every position. %d against %d. That is sparse connection "
           "and weight sharing, and it is the whole" % (weights_used, len(dense)), 16, "serif", INK)
    f.text(24, 456, "reason a convolution can read a photograph.", 16, "serif", INK)
    frames.append(f)

    # ---- frames 3-5: three layers stacked, one unit traced to the bottom
    SIZES = [9, 7, 5, 3]
    LAYER_EDGES = [conv_edges(SIZES[d], K) for d in range(3)]
    Y = [400, 290, 180, 70 + 40]
    LABELS = ["input pixels", "conv layer 1", "conv layer 2", "conv layer 3"]
    for depth in (1, 2, 3):
        top_unit = (SIZES[depth] - 1) // 2
        reach = trace(LAYER_EDGES[:depth], top_unit)
        formula = 1 + depth * (K - 1)
        assert len(reach) == formula, "the traced field and the formula disagree"
        lit = {depth: {top_unit}}
        for d in range(depth, 0, -1):                     # what each layer below contributes
            lit[d - 1] = {j for (i, j, _) in LAYER_EDGES[d - 1] if i in lit[d]}

        f = frame("Stacked windows see further",
                  "Every unit reads three below it. Follow one unit at the top down to the "
                  "pixels it depends on.", 520)
        centres = {}
        for d in range(depth + 1):
            centres[d] = units(f, SIZES[d], Y[d], LABELS[d], lit.get(d, ()),
                               col=MARK if d else FLAG)
        for d in range(depth):                            # every wire, faint
            for i, j, _ in LAYER_EDGES[d]:
                on = i in lit.get(d + 1, ()) and j in lit.get(d, ())
                f.line(centres[d][j], Y[d], centres[d + 1][i], Y[d + 1] + 30,
                       MARK if on else blend(WHITE, RULE, .9), 2.0 if on else 1.0)
        f.text(24, 470, "%d layer%s deep, one unit depends on %d input pixels: 1 + %d x (3 - 1) "
               "= %d. In 2-D the same happens" % (depth, "" if depth == 1 else "s", len(reach),
                                                  depth, formula), 15.5, "serif", INK)
        f.text(24, 494, "in both directions, so the patch is %d x %d." % (formula, formula),
               15.5, "serif", INK)
        frames.append(f)

    D.save_gif(frames, os.path.join(out, "receptive.gif"), ms=2600, hold_last=3600)
    return len(dense), len(edges), [1 + d * (K - 1) for d in (1, 2, 3)]


# ================================================================== 2. separable
def gif_separable(out, img):
    """Channels as tiles, connections as lines: regular, depthwise, then pointwise."""
    CIN, COUT, K = 3, 4, 3
    rng = np.random.default_rng(4)
    planes = [img[:, :, c].astype(np.float32) for c in (2, 1, 0)]          # R, G, B

    # regular: every output channel is a 3 x 3 x 3 filter over all three input planes
    reg_k = rng.normal(0, 0.5, (COUT, CIN, K, K)).astype(np.float32)
    regular = [sum(cv2.filter2D(planes[c], -1, reg_k[o, c]) for c in range(CIN)) for o in range(COUT)]

    # depthwise: one 3 x 3 per input plane, no mixing
    dw_k = rng.normal(0, 0.5, (CIN, K, K)).astype(np.float32)
    depthwise = [cv2.filter2D(planes[c], -1, dw_k[c]) for c in range(CIN)]

    # pointwise: at every pixel, mix the depthwise planes with a 4 x 3 matrix
    pw = rng.normal(0, 0.6, (COUT, CIN)).astype(np.float32)
    pointwise = [sum(pw[o, c] * depthwise[c] for c in range(CIN)) for o in range(COUT)]
    stack = np.stack(depthwise, -1)
    assert np.allclose(np.stack(pointwise, -1), stack @ pw.T, atol=1e-2), "pointwise is not a 1x1 mix"

    # the counts, for the drawing and for the real layer on the next line
    reg_small = K * K * CIN * COUT + COUT
    dw_small = K * K * CIN + CIN
    pw_small = CIN * COUT + COUT
    RC_IN, RC_OUT = 128, 256
    reg_real = (K * K * RC_IN + 1) * RC_OUT
    sep_real = (K * K + 1) * RC_IN + (RC_IN + 1) * RC_OUT
    assert (reg_real, sep_real) == (295_168, 34_304)

    def tile(a):
        a = a - a.min()
        a = (255 * a / (a.max() or 1)).astype(np.uint8)
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)

    def column(f, x, maps, top, label, col, names=None, size=62, gap=14):
        f.text(x + size / 2, top - 22, label, 13, "monob", col, anchor="ma")
        ys = []
        for i, m in enumerate(maps):
            y = top + i * (size + gap)
            f.image(tile(m), x, y, size, size)
            f.rect(x, y, x + size, y + size, outline=col, w=1.4)
            if names:
                f.text(x - 8, y + size / 2, names[i], 12.5, "monob", col, anchor="rm")
            ys.append(y + size / 2)
        return ys

    RGB = ["R", "G", "B"]
    frames = []
    STAGES = ["regular", "depthwise", "pointwise", "compare"]
    for stage in STAGES:
        f = frame("Separable convolution: which channel talks to which",
                  "Real R, G and B planes of a photograph, three channels in and four out. "
                  "Every line is one filter.", 520)
        TOP = 128
        if stage == "regular":
            ya = column(f, 140, planes, TOP, "3 in", INK, RGB)
            yb = column(f, 520, regular, TOP, "4 out", FLAG, size=56, gap=10)
            for a in ya:
                for b in yb:
                    f.line(202, a, 520, b, blend(WHITE, FLAG, .6), 1.4)
            f.text(640, 150, "a regular convolution", 15, "bold", FLAG)
            f.text(640, 176, "every output reads every input:", 13.5, "serif", INK)
            f.text(640, 198, "%d x %d = %d lines," % (CIN, COUT, CIN * COUT), 13.5, "mono", INK)
            f.text(640, 220, "each one a 3 x 3 filter", 13.5, "serif", INK)
            f.text(640, 250, "%d weights here" % reg_small, 14, "monob", FLAG)
        else:
            ya = column(f, 60, planes, TOP, "3 in", INK, RGB)
            yb = column(f, 330, depthwise, TOP, "depthwise", MARK)
            for c in range(CIN):                          # one line per channel, no mixing
                f.line(122, ya[c], 330, yb[c], MARK, 2.2)
            f.text(226, TOP + 3 * 76 + 6, "3 lines, one 3 x 3 each", 12, "mono", MARK, anchor="ma")
            f.text(226, TOP + 3 * 76 + 24, "%d weights" % dw_small, 12.5, "monob", MARK, anchor="ma")
            if stage in ("pointwise", "compare"):
                yc = column(f, 620, pointwise, TOP, "pointwise", GREEN, size=56, gap=10)
                for b in yb:
                    for c_ in yc:
                        f.line(392, b, 620, c_, blend(WHITE, GREEN, .7), 1.4)
                f.text(506, TOP + 3 * 76 + 6, "12 lines, one number each", 12, "mono", GREEN, anchor="ma")
                f.text(506, TOP + 3 * 76 + 24, "%d weights" % pw_small, 12.5, "monob", GREEN, anchor="ma")
            f.text(720, 150 if stage == "depthwise" else 470, "", 1, "serif", INK)
            if stage == "depthwise":
                f.text(460, 150, "step 1, space only:", 15, "bold", MARK)
                f.text(460, 176, "each channel gets its own 3 x 3,", 13.5, "serif", INK)
                f.text(460, 198, "and no channel sees another.", 13.5, "serif", INK)

        if stage == "compare":
            f.text(24, 416, "Here: %d weights for the regular layer, %d + %d = %d for the pair. "
                   "Same %d maps out." % (reg_small, dw_small, pw_small, dw_small + pw_small, COUT),
                   15.5, "serif", INK)
            f.text(24, 442, "Xception's real layer, 128 channels in and 256 out: %s against %s - "
                   "%.1f times fewer." % ("{:,}".format(reg_real), "{:,}".format(sep_real),
                                          reg_real / sep_real), 15.5, "serif", INK)
            f.text(24, 468, "The saving comes from never paying for space and depth in the same "
                   "filter: 3 x 3 is paid per channel, mixing is paid per pixel.",
                   15.5, "serif", QUIET)
        elif stage == "pointwise":
            f.text(24, 442, "Step 2, depth only: a 1 x 1 filter reads one pixel across all the "
                   "channels and mixes them - a weighted sum, 4 of them.", 15.5, "serif", INK)
        elif stage == "regular":
            f.text(24, 442, "A regular layer does space and depth in one filter: every one of the "
                   "12 lines carries its own 3 x 3.", 15.5, "serif", INK)
        else:
            f.text(24, 442, "The depthwise step never mixes channels: R stays R. It only looks "
                   "at the neighbourhood, one plane at a time.", 15.5, "serif", INK)
        f.text(24, 494, "every tile is a real output: cv2.filter2D per channel, and the 1 x 1 "
               "mix checked against a matrix product", 12.5, "mono", GREEN)
        frames.append(f)
    D.save_gif(frames, os.path.join(out, "separable.gif"), ms=2400, hold_last=3600)
    return reg_real, sep_real


def main(out, img=None):
    if img is None:
        img = cv2.imread(os.path.join(CV, "Chapter 4", "session 1", "images", "nature.jpg"))
        img = cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA)
    dense, conv, rf = gif_receptive(out)
    reg, sep = gif_separable(out, img)
    print("wiring figures: dense %d vs conv %d connections | receptive field %s | "
          "separable %s vs %s" % (dense, conv, rf, "{:,}".format(reg), "{:,}".format(sep)))


if __name__ == "__main__":
    main(os.path.join(HERE, "images"))
