#!/usr/bin/env python3
"""Draw the thirteen generated figures for the Chapter 5 slides, into slides/images/.

Only numpy and Pillow are needed. Every picture that shows a convolution, a pooling
result or a mask is computed here rather than drawn by hand, so changing a number
below changes the picture.

    python3 make_figures.py
"""
import base64, io, math, os, re, sys
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)

SERIF   = "/usr/share/fonts/opentype/stix-word/STIX-Regular.otf"
SERIF_B = "/usr/share/fonts/opentype/stix-word/STIX-Bold.otf"
MONO    = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
if not os.path.exists(SERIF):                      # fall back to whatever is installed
    SERIF = SERIF_B = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"

INK, MUTED, LINE, FAINT = (22, 36, 46), (90, 107, 118), (203, 212, 217), (232, 237, 239)
SURF, ACC, RED, GREEN, AMBER = (253, 253, 252), (42, 120, 214), (200, 57, 63), (47, 143, 82), (193, 132, 31)
SS, DEV = 2, 2                                     # supersample, then device pixels


def font(px, kind="serif", scale=1):
    path = {"serif": SERIF, "bold": SERIF_B, "mono": MONO}[kind]
    size = int(round(px * scale))
    if kind in ("serif", "bold"):
        size = int(round(size * 1.12))             # STIX runs small at a given px
    return ImageFont.truetype(path, size)


class Fig:
    """A canvas measured in CSS pixels."""

    def __init__(self, w, h, bg=SURF):
        self.w, self.h, self.s = w, h, SS * DEV
        self.im = Image.new("RGB", (w * self.s, h * self.s), bg)
        self.d = ImageDraw.Draw(self.im)

    def _p(self, *v):
        return [x * self.s for x in v]

    def line(self, x0, y0, x1, y1, fill=LINE, w=1):
        self.d.line(self._p(x0, y0, x1, y1), fill=fill, width=max(1, int(w * self.s)))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, w=1, r=0):
        box, wid = self._p(x0, y0, x1, y1), max(1, int(w * self.s))
        if r:
            self.d.rounded_rectangle(box, radius=r * self.s, fill=fill, outline=outline, width=wid)
        else:
            self.d.rectangle(box, fill=fill, outline=outline, width=wid)

    def text(self, x, y, s, px=12, kind="serif", fill=INK, anchor="la"):
        self.d.text(self._p(x, y), s, font=font(px, kind, self.s), fill=fill, anchor=anchor)

    def tw(self, s, px=12, kind="serif"):
        return self.d.textlength(s, font=font(px, kind, self.s)) / self.s

    def paste(self, arr, x, y, w, h, border=LINE, nearest=False):
        if not isinstance(arr, Image.Image):
            arr = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        im = arr.convert("RGB").resize((int(w * self.s), int(h * self.s)),
                                       Image.NEAREST if nearest else Image.LANCZOS)
        self.im.paste(im, (int(x * self.s), int(y * self.s)))
        if border:
            self.rect(x, y, x + w, y + h, outline=border, w=1)

    def out(self):
        return self.im.resize((self.w * DEV, self.h * DEV), Image.LANCZOS)


def arr(f, x0, y0, x1, y1, fill=MUTED, w=1.2, head=4.5):
    a = math.atan2(y1 - y0, x1 - x0)
    f.line(x0, y0, x1, y1, fill, w)
    p = [(x1, y1),
         (x1 - head * math.cos(a - 0.42), y1 - head * math.sin(a - 0.42)),
         (x1 - head * math.cos(a + 0.42), y1 - head * math.sin(a + 0.42))]
    f.d.polygon([c for pt in p for c in f._p(*pt)], fill=fill)


def conv2d(a, k, pad="edge"):
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    p = np.pad(a, ((ph, ph), (pw, pw)), mode=pad)
    out = np.zeros_like(a, dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += p[i:i + a.shape[0], j:j + a.shape[1]] * k[i, j]
    return out


def norm(a, lo=0, hi=255):
    a = np.asarray(a, dtype=np.float64)
    mn, mx = a.min(), a.max()
    return np.full_like(a, (lo + hi) / 2) if mx - mn < 1e-9 else lo + (a - mn) / (mx - mn) * (hi - lo)


def stretch(r, pct=99.3, gamma=0.55):
    hi = np.percentile(r, pct)
    return 255 * np.clip(r / max(hi, 1e-6), 0, 1) ** gamma


# --------------------------------------------------------------------------- #
#  the source photographs, both already in the course
# --------------------------------------------------------------------------- #
def coins(max_side=300):
    im = Image.open(os.path.join(CV, "Chapter 4", "coins.jpg")).convert("L")
    im.thumbnail((max_side, max_side))
    return np.asarray(im, dtype=np.float64)


def capybara(max_side=300):
    """The capybara photo from Chapter 4, session 1."""
    im = Image.open(os.path.join(CV, "Chapter 4", "session 1", "images", "nature.jpg")).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


# --------------------------------------------------------------------------- #
#  figure 1 — receptive fields
# --------------------------------------------------------------------------- #
def fig_rf():
    W, H = 560, 262
    f = Fig(W, H)
    f.text(16, 12, "One neuron looks at a small window — but a stack looks wide", 15, "bold")
    f.text(16, 40, "Each neuron is wired to a 3-wide window of the layer below, not to the whole image.",
           12.5, "serif", MUTED)
    rows = [(9, 190, "input pixels"), (7, 128, "conv layer 1"), (5, 66, "conv layer 2")]
    cell, gap = 34, 3
    xs = {}
    for n, y, _ in rows:
        total = n * cell + (n - 1) * gap
        xs[n] = [(W - total) / 2 + i * (cell + gap) for i in range(n)]
    lit = {5: {2}, 7: {2, 3, 4}, 9: {2, 3, 4, 5, 6}}
    for n, y, label in rows:
        for i, x in enumerate(xs[n]):
            on = i in lit[n]
            f.rect(x, y, x + cell, y + 24, fill=(224, 235, 250) if on else SURF,
                   outline=ACC if on else LINE, w=1.2 if on else 1, r=2)
        f.text(xs[n][0] - 12, y + 12, label, 12, "serif", MUTED, anchor="rm")
    mid = lambda n, i, y, top=True: (xs[n][i] + cell / 2, y + (0 if top else 24))
    for i in lit[7]:
        for j in range(i, i + 3):
            arr(f, *mid(9, j, 190), *mid(7, i, 128, False), fill=(150, 186, 232), w=1, head=3.5)
    for j in lit[7]:
        arr(f, *mid(7, j, 128), *mid(5, 2, 66, False), fill=ACC, w=1.2, head=4)
    xl, xr = xs[9][2], xs[9][6] + cell
    f.line(xl, 226, xr, 226, MUTED, 1)
    f.line(xl, 222, xl, 226, MUTED, 1)
    f.line(xr, 222, xr, 226, MUTED, 1)
    f.text((xl + xr) / 2, 232, "this one neuron ends up seeing 5 pixels", 12.5, "serif", MUTED, anchor="ma")
    return f


# --------------------------------------------------------------------------- #
#  figure 2 — strides
# --------------------------------------------------------------------------- #
def fig_stride():
    W, H = 560, 268
    f = Fig(W, H)
    f.text(16, 12, "strides decides how far the window jumps", 15, "bold")
    f.text(16, 36, "A 7×7 input and a 3×3 window. Bigger jumps mean fewer stops, so a smaller output.",
           12.5, "serif", MUTED)

    def grid(x0, y0, n, cell, fill=None):
        for r in range(n):
            for c in range(n):
                f.rect(x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell,
                       fill=fill or SURF, outline=LINE, w=0.6)
        f.rect(x0, y0, x0 + n * cell, y0 + n * cell, outline=MUTED, w=1)

    CELL = 15
    for s, out_n, gx in [(1, 5, 16), (2, 3, 300)]:
        gy = 80
        grid(gx, gy, 7, CELL)
        for off, col in ((0, RED), (s, ACC)):        # two stops, one jump apart
            f.rect(gx + off * CELL, gy, gx + (off + 3) * CELL, gy + 3 * CELL, outline=col, w=1.6)
        ya = gy + 7 * CELL + 9
        f.line(gx + 1.5 * CELL, ya, gx + (1.5 + s) * CELL, ya, MUTED, 1)
        for e in (1.5, 1.5 + s):
            f.line(gx + e * CELL, ya - 3, gx + e * CELL, ya + 3, MUTED, 1)
        f.text(gx + (1.5 + s / 2) * CELL, ya + 6, "jump %d" % s, 11.5, "serif", MUTED, anchor="ma")
        f.text(gx, gy - 13, "strides=%d" % s, 12, "mono", INK)
        ax = gx + 7 * CELL + 14
        arr(f, ax, gy + 3.5 * CELL, ax + 24, gy + 3.5 * CELL, MUTED, 1.2)
        ox, oy = ax + 34, gy + (7 - out_n) * CELL / 2
        grid(ox, oy, out_n, CELL, fill=(233, 241, 252))
        f.text(ox, oy - 13, "%d×%d output" % (out_n, out_n), 12, "mono", ACC)
    f.text(16, 236, 'With padding="valid", output = ceil((7 − 3 + 1) / strides): '
                    "5 stops at strides=1, 3 at strides=2.", 12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 3 — padding
# --------------------------------------------------------------------------- #
def fig_padding():
    """The two padding modes, with the output size derived rather than asserted."""
    IN_N, K, S = 13, 6, 5

    # the ground truth: slide the window and see where it can actually stand
    valid_stops = [i for i in range(0, IN_N) if i + K <= IN_N and i % S == 0]
    assert valid_stops == list(range(0, IN_N - K + 1, S))
    n_valid = len(valid_stops)
    assert n_valid == math.floor((IN_N - K) / S) + 1, "the valid formula disagrees with the window"
    ignored = IN_N - (valid_stops[-1] + K)

    out_same = math.ceil(IN_N / S)
    pad_total = max((out_same - 1) * S + K - IN_N, 0)
    pad_l, pad_r = pad_total // 2, pad_total - pad_total // 2      # TensorFlow puts the extra on the right
    same_stops = list(range(0, out_same * S, S))
    padded_n = IN_N + pad_total
    assert all(st + K <= padded_n for st in same_stops), "a same-padded window ran off the end"
    assert len(same_stops) == out_same

    W, H = 1120, 516
    f = Fig(W, H)
    CELL, GAP = 30, 3
    PITCH = CELL + GAP
    rng = np.random.default_rng(5)
    pixels = rng.integers(20, 250, IN_N)

    f.text(24, 16, "padding decides what happens at the edge", 20, "bold")
    f.text(24, 46, "One row of %d pixels, a %d-wide window, jumping %d at a time. The only "
           "difference below is the padding." % (IN_N, K, S), 13.5, "serif", MUTED)

    def case(y0, label, stops, n_cells, x_start, n_out, zeros=(), cross=(), col=ACC, pad_left=0):
        f.text(24, y0, label, 14, "mono", INK)
        f.text(24 + f.tw(label, 14, "mono") + 14, y0 + 1, "%d outputs" % n_out, 13.5, "serif", col)
        y_out, y_bar, y_in = y0 + 28, y0 + 66, y0 + 104
        xs = [x_start + i * PITCH for i in range(n_cells)]
        for i, x in enumerate(xs):
            z = i in zeros
            val = None if z else pixels[i - pad_left]          # the same pixels, shifted by the pad
            f.rect(x, y_in, x + CELL, y_in + 30, fill=(238, 241, 243) if z else SURF,
                   outline=LINE, w=0.8, r=2)
            f.text(x + CELL / 2, y_in + 15, "0" if z else str(int(val)), 11.5, "mono",
                   MUTED if z else INK, anchor="mm")
            if i in cross:
                f.line(x + 6, y_in + 7, x + CELL - 6, y_in + 23, (206, 148, 150), 1.6)
                f.line(x + CELL - 6, y_in + 7, x + 6, y_in + 23, (206, 148, 150), 1.6)
        tints = [(224, 235, 250), (236, 243, 252)]
        for k, st in enumerate(stops):
            xa, xb = xs[st], xs[st + K - 1] + CELL
            yb = y_bar + (0 if k % 2 == 0 else 12)
            f.rect(xa, yb, xb, yb + 10, fill=tints[k % 2], outline=col, w=1.0, r=3)
            cx = (xa + xb) / 2
            f.rect(cx - CELL * 0.9, y_out, cx + CELL * 0.9, y_out + 26,
                   fill=(233, 241, 252), outline=col, w=1.3, r=2)
            f.text(cx, y_out + 13, "out %d" % (k + 1), 11, "mono", col, anchor="mm")
            arr(f, cx, yb - 1, cx, y_out + 28, col, 1, 3.5)
            arr(f, cx, y_in - 1, cx, yb + 12, col, 1, 3.5)
        return y_in

    y1 = case(90, 'padding="valid"', valid_stops, IN_N, 24, n_valid,
              cross=set(range(valid_stops[-1] + K, IN_N)), col=ACC)
    f.text(24, y1 + 40, "The window runs out of room, so the last %d pixels are never read: "
           "the row shrinks from %d to %d." % (ignored, IN_N, n_valid), 13.5, "serif", RED)

    y2 = case(290, 'padding="same"', same_stops, padded_n, 24, out_same,
              zeros=set(range(pad_l)) | set(range(pad_l + IN_N, padded_n)), col=GREEN, pad_left=pad_l)
    f.text(24, y2 + 40, "%d zero on the left and %d on the right, so every pixel gets a full "
           "turn and the row keeps its length." % (pad_l, pad_r), 13.5, "serif", GREEN)

    # the arithmetic, on the right, so the rule travels off this slide
    bx = 700
    f.rect(bx - 16, 84, W - 24, 434, fill=(250, 251, 252), outline=FAINT, w=1, r=6)
    f.text(bx, 100, "the rule, for any row", 13, "mono", INK)
    rows = [('padding="valid"', "out = floor((n - k) / s) + 1",
             "= floor((%d - %d) / %d) + 1 = %d" % (IN_N, K, S, n_valid)),
            ("", "pixels never read = n - (last stop + k)", "= %d" % ignored),
            ('padding="same"', "out = ceil(n / s)", "= ceil(%d / %d) = %d" % (IN_N, S, out_same)),
            ("", "pad = (out - 1) * s + k - n", "= (%d - 1) * %d + %d - %d = %d"
             % (out_same, S, K, IN_N, pad_total)),
            ("", "left = pad // 2, right = the rest", "= %d and %d" % (pad_l, pad_r))]
    y = 124
    for head, rule, value in rows:
        if head:
            f.text(bx, y, head, 12.5, "mono", ACC if "valid" in head else GREEN)
            y += 22
        f.text(bx + 8, y, rule, 12, "mono", MUTED)
        f.text(bx + 8, y + 18, value, 12, "mono", INK)
        y += 40
    # the textbook forms, which are these same two rules with the stride set to 1
    one_valid = IN_N - K + 1
    p_same = (K - 1) // 2
    one_same = IN_N + 2 * p_same - K + 1
    assert one_valid == math.floor((IN_N - K) / 1) + 1
    assert one_same == IN_N - (K - 1) % 2                   # odd k keeps the length, even k loses one
    f.text(bx, y + 4, "at stride 1, the forms you will see in books:", 12.5, "serif", MUTED)
    f.text(bx + 8, y + 26, "out = n - f + 1 = %d - %d + 1 = %d" % (IN_N, K, one_valid), 12, "mono", ACC)
    f.text(bx + 8, y + 46, "out = n + 2p - f + 1 = %d + %d - %d + 1 = %d"
           % (IN_N, 2 * p_same, K, one_same), 12, "mono", GREEN)
    f.text(bx, y + 68, "An even window has no symmetric padding that", 12.5, "serif", MUTED)
    f.text(bx, y + 86, "keeps the length: %d, not %d. Striding matters too." % (one_same, IN_N), 12.5, "serif", MUTED)

    f.text(24, 476, "The stops above were found by sliding the window; the formulas on the right "
           "were checked against them.", 13, "mono", GREEN)
    return f


# --------------------------------------------------------------------------- #
#  figure 4 — a filter is a picture of weights
# --------------------------------------------------------------------------- #
def _line_kernels():
    vk = np.zeros((7, 7))
    vk[:, 3], vk[:, 1], vk[:, 5] = 2.0, -1.0, -1.0
    return vk, vk.T


def fig_filters():
    g = coins()
    vk, hk = _line_kernels()
    maps = [g, stretch(np.abs(conv2d(g, vk))), stretch(np.abs(conv2d(g, hk)))]
    IW = 170
    IH = int(round(IW * g.shape[0] / g.shape[1]))
    f = Fig(560, 100 + IH + 58)
    f.text(16, 12, "A filter is a small picture of weights", 15, "bold")
    f.text(16, 36, "Slide the same 7×7 window everywhere, and its answers form one feature map.",
           12.5, "serif", MUTED)

    def glyph(x, y, k, size=26):
        n, c = k.shape[0], 26 / k.shape[0]
        for r in range(n):
            for col in range(n):
                v = k[r, col]
                f.rect(x + col * c, y + r * c, x + (col + 1) * c, y + (r + 1) * c,
                       fill=(30, 40, 48) if v < 0 else ((255, 255, 255) if v > 0 else (150, 158, 164)))
        f.rect(x, y, x + size, y + size, outline=LINE, w=1)

    for i, (lab, m) in enumerate(zip(["the input", "vertical-line filter", "horizontal-line filter"], maps)):
        x = 16 + i * (IW + 14)
        if i:
            glyph(x, 58, vk if i == 1 else hk)
            f.text(x + 34, 71, lab, 12.5, "serif", INK, anchor="lm")
        else:
            f.text(x, 71, lab, 12.5, "serif", INK, anchor="lm")
        f.paste(m if i else norm(m), x, 92, IW, IH)
    f.text(16, 92 + IH + 12,
           "The window holds 2 in its middle column and −1 either side, so it answers one question:",
           12.5, "serif", MUTED)
    f.text(16, 92 + IH + 30,
           "is there a vertical line here? Turn it on its side and it asks about horizontal lines instead.",
           12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 5 — a bank of filters
# --------------------------------------------------------------------------- #
def fig_maps():
    g = coins()

    def oriented(theta, n):
        k = np.zeros((n, n))
        c, band = (n - 1) / 2, max(1.0, n / 10)
        for r in range(n):
            for col in range(n):
                d = -(col - c) * np.sin(theta) + (r - c) * np.cos(theta)
                if abs(d) < band:
                    k[r, col] = 2.0
                elif abs(d) < 3 * band:
                    k[r, col] = -1.0
        return k - k.sum() / k.size                # zero-sum: ignore flat brightness

    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    names = ["0°", "45°", "90°", "135°"]
    ks = [oriented(a, 5) for a in angles] + [oriented(a, 13) for a in angles]
    tags = ["5×5 at " + n for n in names] + ["13×13 at " + n for n in names]

    MW = 122
    MH = int(round(MW * g.shape[0] / g.shape[1]))
    f = Fig(560, 74 + 2 * (MH + 30) + 34)
    f.text(16, 12, "One filter makes one feature map — a layer holds dozens", 15, "bold")
    f.text(16, 36, "Eight line detectors over the same coins: four directions, at two window sizes.",
           12.5, "serif", MUTED)
    for i, k in enumerate(ks):
        x = 16 + (i % 4) * (MW + 14)
        y = 74 + (i // 4) * (MH + 30)
        n, c = k.shape[0], 18 / k.shape[0]
        lo, hi = k.min(), k.max()
        for r in range(n):
            for col in range(n):
                v = int(round(24 + (k[r, col] - lo) / max(hi - lo, 1e-9) * 226))
                f.rect(x + col * c, y + r * c, x + (col + 1) * c, y + (r + 1) * c, fill=(v, v, v))
        f.rect(x, y, x + 18, y + 18, outline=LINE, w=1)
        f.text(x + 24, y + 9, tags[i], 11.5, "serif", MUTED, anchor="lm")
        f.paste(stretch(np.abs(conv2d(g, k))), x, y + 24, MW, MH)
    f.text(16, f.h - 26, "Conv2D(32, 3) holds thirty-two windows like these, and training picks every number in them.",
           12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 6 — max pooling and a small shift
# --------------------------------------------------------------------------- #
def fig_invariance():
    G = np.zeros((8, 8), dtype=int)
    G[1:7, 2:5] = 1
    G[3, 3] = G[4, 3] = 0

    def slide(a, n):
        out = np.zeros_like(a)
        if n:
            out[:, n:] = a[:, :-n]
            return out
        return a.copy()

    def maxpool(a, k=2, s=2):
        n, m = (a.shape[0] - k) // s + 1, (a.shape[1] - k) // s + 1
        return np.array([[a[r * s:r * s + k, c * s:c * s + k].max() for c in range(m)] for r in range(n)])

    ins = [slide(G, n) for n in (0, 1, 2)]
    outs = [maxpool(a) for a in ins]
    assert np.array_equal(outs[0], outs[1]), "A and B should pool to the same thing"
    assert np.array_equal(outs[2][:, 1:], outs[0][:, :-1]), "C should be A shifted one cell"

    CI, CO = 15, 22
    W, H = 560, 384
    f = Fig(W, H)
    f.text(16, 12, "Max pooling shrugs off a small shift", 15, "bold")
    f.text(16, 36, "The same shape at three positions, each through MaxPool2D(pool_size=2).",
           12.5, "serif", MUTED)

    def grid(x, y, a, cell, on):
        for r in range(a.shape[0]):
            for c in range(a.shape[1]):
                f.rect(x + c * cell, y + r * cell, x + (c + 1) * cell, y + (r + 1) * cell,
                       fill=on if a[r, c] else SURF, outline=LINE, w=0.7)
        f.rect(x, y, x + a.shape[1] * cell, y + a.shape[0] * cell, outline=MUTED, w=1)

    colw, gapx = 8 * CI, 40
    x0 = (W - (3 * colw + 2 * gapx)) / 2
    for i, lab in enumerate(["A — as it is", "B — moved 1 pixel", "C — moved 2 pixels"]):
        x = x0 + i * (colw + gapx)
        f.text(x, 60, lab, 12.5, "serif", INK)
        grid(x, 82, ins[i], CI, (46, 72, 96))
        ay = 82 + 8 * CI
        arr(f, x + colw / 2, ay + 6, x + colw / 2, ay + 26, MUTED, 1.1)
        grid(x + (colw - 4 * CO) / 2, ay + 32, outs[i], CO, (46, 72, 96) if i < 2 else (31, 92, 56))
    base = 82 + 8 * CI + 32 + 4 * CO
    f.text(16, base + 20, "A and B come out identical — the shift vanished. C, moved a whole pool step, comes out",
           12.5, "serif", MUTED)
    f.text(16, base + 38, "shifted by one cell instead. Pooling buys tolerance, not immunity.",
           12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 7 — invariance against equivariance
# --------------------------------------------------------------------------- #
def fig_equivariance():
    src = np.asarray(Image.open(os.path.join(CV, "Chapter 4", "coins.jpg")).convert("L"), dtype=np.float64)
    coin = src[154:220, 313:382]                      # one coin, measured off the photo
    paper = float(np.median(src[16:21, 8:48]))
    SHIFT, TW, TH = 26, 150, 110

    def tile_at(x):
        t = np.full((TH, TW), paper)
        y = (TH - coin.shape[0]) // 2
        t[y:y + coin.shape[0], x:x + coin.shape[1]] = coin
        return t

    pair = [tile_at(10), tile_at(10 + SHIFT)]
    # the threshold comes from the two greys themselves, so it holds whichever is the brighter
    cut = (float(coin.mean()) + paper) / 2
    darker = float(coin.mean()) < paper
    masks = [((p < cut) if darker else (p > cut)).astype(np.uint8) for p in pair]
    cx = [np.nonzero(m)[1].mean() for m in masks]
    assert abs((cx[1] - cx[0]) - SHIFT) < 0.6, "the mask did not follow the input exactly"

    IMG = 92
    IH = IMG * TH / TW
    W, H = 560, 296
    f = Fig(W, H)
    f.text(16, 12, "Invariance keeps the answer still; equivariance makes it follow", 15, "bold")
    f.text(16, 36, "The same coin, then the same coin moved %d pixels right." % SHIFT, 12.5, "serif", MUTED)
    X0, PAIR, GAP = 16 + 82, IMG + 24 + IMG, 22
    for y, title, kind in [(74, "classification is invariant", "label"),
                           (176, "segmentation is equivariant", "mask")]:
        head, tail = title.split()[0], " ".join(title.split()[1:])
        f.text(16, y + IH / 2 - 16, head, 12.5, "serif", INK)
        f.text(16, y + IH / 2 + 2, tail, 12.5, "serif", MUTED)
        for k in range(2):
            x = X0 + k * (PAIR + GAP)
            f.paste(pair[k], x, y, IMG, IH)
            arr(f, x + IMG + 4, y + IH / 2, x + IMG + 20, y + IH / 2, MUTED, 1.2)
            ox = x + IMG + 24
            if kind == "label":
                f.rect(ox, y + IH / 2 - 16, ox + IMG, y + IH / 2 + 16, fill=SURF, outline=LINE, w=1, r=3)
                f.text(ox + IMG / 2, y + IH / 2, "“coin”", 15, "serif", INK, anchor="mm")
            else:
                rgb = np.full(masks[k].shape + (3,), 250, dtype=np.uint8)
                rgb[masks[k] == 1] = (42, 120, 214)
                f.paste(rgb, ox, y, IMG, IH)
    f.text(16, 270, "Move the input and the label does not budge; the mask moves with it, pixel for pixel.",
           12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 8 — the ImageNet timeline
# --------------------------------------------------------------------------- #
def fig_ilsvrc():
    data = [(2010, 28.2, "shallow"), (2011, 25.8, "shallow"), (2012, 16.4, "AlexNet"),
            (2013, 11.7, "ZFNet"), (2014, 6.7, "GoogLeNet"), (2015, 3.57, "ResNet"),
            (2016, 2.99, "Trimps"), (2017, 2.25, "SENet")]
    HUMAN = 5.1
    W, H = 560, 358
    f = Fig(W, H)
    f.text(16, 12, "Eight years of ImageNet", 15, "bold")
    f.text(16, 36, "Top-five error on the ILSVRC classification task — the share of images whose correct",
           12.5, "serif", MUTED)
    f.text(16, 54, "label was missing from the model's five best guesses.", 12.5, "serif", MUTED)
    PT, PB, PL, YMAX = 114, 258, 44, 30
    ypx = lambda v: PB - v / YMAX * (PB - PT)
    for g in (0, 10, 20, 30):
        f.line(PL, ypx(g), W - 16, ypx(g), FAINT if g else LINE, 1)
        f.text(PL - 8, ypx(g), "%d%%" % g, 11.5, "serif", MUTED, anchor="rm")
    yh = ypx(HUMAN)
    for xx in range(int(PL), W - 16, 8):
        f.line(xx, yh, min(xx + 4, W - 16), yh, RED, 1.2)
    f.text(W - 18, 162, "people get about %.1f%% wrong" % HUMAN, 11.5, "serif", RED, anchor="ra")
    slot = (W - 16 - PL) / len(data)
    bw = slot * 0.56
    for i, (yr, err, who) in enumerate(data):
        x, y = PL + i * slot + (slot - bw) / 2, ypx(err)
        deep = yr >= 2012
        f.rect(x, y, x + bw, PB, fill=ACC if deep else (176, 188, 197), r=2)
        # a bar under the human line gets its label above the line, never struck through by it
        f.text(x + bw / 2, (yh - 18) if err < HUMAN else (y - 15), "%g" % err, 11.5, "mono",
               ACC if deep else MUTED, anchor="ma")
        f.text(x + bw / 2, PB + 6, str(yr), 11.5, "serif", MUTED, anchor="ma")
        f.text(x + bw / 2, PB + 22, who, 11, "serif", INK if deep else MUTED, anchor="ma")
    # name the two groups on the plot: the colour is carrying meaning, so it needs a label
    pre = [d for d in data if d[0] < 2012]
    post = [d for d in data if d[0] >= 2012]
    x_pre = PL + (len(pre) / 2.0) * slot
    x_post = PL + (len(pre) + len(post) / 2.0) * slot
    f.line(PL + 4, PT - 16, PL + len(pre) * slot - 4, PT - 16, (176, 188, 197), 1.4)
    f.line(PL + len(pre) * slot + 4, PT - 16, W - 20, PT - 16, ACC, 1.4)
    f.text(x_pre, PT - 32, "before CNNs", 11.5, "serif", MUTED, anchor="ma")
    f.text(x_post, PT - 32, "every winner is a convolutional network", 11.5, "serif", ACC, anchor="ma")

    drop = pre[-1][1] / post[-1][1]
    f.text(16, 304, "2012 is where convolutional networks arrive, and the error falls %.0f-fold "
           "in five years." % drop, 12.5, "serif", MUTED)
    f.text(16, 322, "By 2015 the machines are past the human line - on this task, with these "
           "thousand classes.", 12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 9 — data augmentation
# --------------------------------------------------------------------------- #
def fig_augment():
    base = capybara()
    w, h = base.size

    def shifted(im, dx, dy):
        a = np.asarray(im)
        return Image.fromarray(np.pad(a, ((dy, 0), (dx, 0), (0, 0)), mode="edge")[:a.shape[0], :a.shape[1]])

    def zoomed(im, z):
        cw, ch = int(w / z), int(h / z)
        box = ((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch)
        return im.crop(box).resize((w, h), Image.LANCZOS)

    variants = [("the original", base),
                ("flipped left-right", base.transpose(Image.FLIP_LEFT_RIGHT)),
                ("shifted 18 px", shifted(base, 18, 10)),
                ("rotated 8°", base.rotate(8, resample=Image.BICUBIC, fillcolor=(255, 255, 255))),
                ("brighter", ImageEnhance.Brightness(base).enhance(1.35)),
                ("zoomed in 1.3×", zoomed(base, 1.3))]
    TW = 170
    TH = int(round(TW * h / w))
    f = Fig(560, 62 + 2 * (TH + 26) + 24)
    f.text(16, 12, "Data augmentation: one photo, six training images", 15, "bold")
    f.text(16, 36, "Every copy is still a capybara, so the new labels cost nothing.", 12.5, "serif", MUTED)
    for i, (lab, im) in enumerate(variants):
        x = 16 + (i % 3) * (TW + 12)
        y = 66 + (i // 3) * (TH + 26)
        f.paste(im, x, y, TW, TH)
        f.text(x, y + TH + 5, lab, 11.5, "serif", INK if i == 0 else MUTED)
    f.text(16, f.h - 20, "It is regularisation: the model can no longer memorise one exact position, pose or light.",
           12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 10 — the inception module
# --------------------------------------------------------------------------- #
def fig_inception():
    W, H = 560, 346
    f = Fig(W, H)
    f.text(16, 12, "The inception module: four window sizes at once", 15, "bold")
    f.text(16, 36, "Instead of choosing between 1×1, 3×3 and 5×5, GoogLeNet runs all of them and",
           12.5, "serif", MUTED)
    f.text(16, 54, "glues the results together along the depth axis.", 12.5, "serif", MUTED)
    BW, BH, GAPX, X0 = 116, 34, 12, 16
    cols = [X0 + i * (BW + GAPX) for i in range(4)]
    Y_CONCAT, Y_UP, Y_LOW, Y_IN = 88, 150, 210, 272

    def box(x, y, w, h, t1, t2=None, fill=(233, 241, 252), outline=ACC):
        f.rect(x, y, x + w, y + h, fill=fill, outline=outline, w=1.2, r=3)
        if t2:
            f.text(x + w / 2, y + h / 2 - 8, t1, 12, "serif", INK, anchor="mm")
            f.text(x + w / 2, y + h / 2 + 8, t2, 11, "mono", MUTED, anchor="mm")
        else:
            f.text(x + w / 2, y + h / 2, t1, 12, "serif", INK, anchor="mm")

    box(X0, Y_CONCAT, cols[3] + BW - X0, BH, "concatenate along depth",
        fill=(228, 243, 233), outline=GREEN)
    upper = [None, ("3×3 conv", "128 maps"), ("5×5 conv", "32 maps"), ("1×1 conv", "32 maps")]
    lower = [("1×1 conv", "64 maps"), ("1×1 conv", "96 first"), ("1×1 conv", "16 first"),
             ("3×3 max pool", "stride 1")]
    for i in range(4):
        x = cols[i]
        if upper[i]:
            box(x, Y_UP, BW, BH, *upper[i])
            arr(f, x + BW / 2, Y_UP - 2, x + BW / 2, Y_CONCAT + BH + 3, MUTED, 1.1)
            arr(f, x + BW / 2, Y_LOW - 2, x + BW / 2, Y_UP + BH + 3, MUTED, 1.1)
        else:
            arr(f, x + BW / 2, Y_LOW - 2, x + BW / 2, Y_CONCAT + BH + 3, MUTED, 1.1)
        box(x, Y_LOW, BW, BH, lower[i][0], lower[i][1],
            fill=(250, 240, 226) if i == 3 else (233, 241, 252), outline=AMBER if i == 3 else ACC)
    f.line(cols[0] + BW / 2, Y_IN, cols[3] + BW / 2, Y_IN, MUTED, 1.1)
    for i in range(4):
        arr(f, cols[i] + BW / 2, Y_IN, cols[i] + BW / 2, Y_LOW + BH + 3, MUTED, 1.1)
    f.line(W / 2, Y_IN + 16, W / 2, Y_IN, MUTED, 1.1)
    f.text(W / 2, Y_IN + 20, "the same input goes to all four", 12, "serif", MUTED, anchor="ma")
    f.text(16, 322, "The 1×1 layers are the trick: they shrink the depth first, so the 5×5 layer above is cheap.",
           12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 11 — the residual unit
# --------------------------------------------------------------------------- #
def fig_residual():
    W, H = 560, 318
    f = Fig(W, H)
    f.text(16, 12, "Inside a residual unit", 15, "bold")
    f.text(16, 36, "Two convolutions, and a wire that carries the input straight past them.",
           12.5, "serif", MUTED)
    BW, BH = 150, 38
    Y_OUT, Y_ADD, Y_C2, Y_C1, Y_IN = 78, 104, 158, 218, 278

    def box(x, y, t1, t2):
        f.rect(x, y, x + BW, y + BH, fill=(233, 241, 252), outline=ACC, w=1.2, r=3)
        f.text(x + BW / 2, y + BH / 2 - 8, t1, 12, "serif", INK, anchor="mm")
        f.text(x + BW / 2, y + BH / 2 + 8, t2, 10.5, "mono", MUTED, anchor="mm")

    def unit(bx, title, proj):
        cx, sx = bx + BW / 2, bx - 46
        f.text(sx, 58, title, 12.5, "serif", INK)
        box(bx, Y_C1, "conv 3×3 " + ("stride 2" if proj else "stride 1"), "BN + ReLU")
        box(bx, Y_C2, "conv 3×3 stride 1", "BN")
        arr(f, cx, Y_C1 - 2, cx, Y_C2 + BH + 3, MUTED, 1.1)
        f.rect(cx - 13, Y_ADD, cx + 13, Y_ADD + 24, fill=(250, 240, 226), outline=AMBER, w=1.2, r=3)
        f.text(cx, Y_ADD + 12, "+", 15, "bold", INK, anchor="mm")
        arr(f, cx, Y_C2 - 2, cx, Y_ADD + 26, MUTED, 1.1)
        arr(f, cx, Y_ADD - 2, cx, Y_OUT, MUTED, 1.1)
        f.text(cx + 18, Y_OUT + 4, "ReLU", 11, "serif", MUTED, anchor="lm")
        arr(f, cx, Y_IN + 12, cx, Y_C1 + BH + 3, MUTED, 1.1)
        f.line(cx, Y_IN + 10, sx, Y_IN + 10, ACC, 1.5)
        if proj:
            f.rect(sx - 39, Y_C1 + 2, sx + 39, Y_C1 + 34, fill=(233, 241, 252), outline=ACC, w=1.2, r=3)
            f.text(sx, Y_C1 + 10, "conv 1×1", 11, "serif", INK, anchor="mm")
            f.text(sx, Y_C1 + 24, "stride 2", 10, "mono", MUTED, anchor="mm")
            f.line(sx, Y_IN + 10, sx, Y_C1 + 34, ACC, 1.5)
            f.line(sx, Y_C1 + 2, sx, Y_ADD + 12, ACC, 1.5)
        else:
            f.line(sx, Y_IN + 10, sx, Y_ADD + 12, ACC, 1.5)
            f.text(sx + 5, Y_C2 + 10, "skip", 11.5, "serif", ACC, anchor="lm")
        arr(f, sx, Y_ADD + 12, cx - 14, Y_ADD + 12, ACC, 1.5)

    unit(70, "when the shapes match", False)
    unit(374, "when the shape changes", True)
    f.text(16, H - 18, "The wire is why the gradient still reaches the bottom of a 152-layer stack.",
           12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 12 — separable convolution
# --------------------------------------------------------------------------- #
def fig_separable():
    CIN, COUT, K = 128, 256, 3
    regular = K * K * CIN * COUT + COUT
    separable = K * K * CIN + CIN * COUT + COUT
    W, H = 560, 352
    f = Fig(W, H)
    f.text(16, 12, "Separable convolution: space first, then depth", 15, "bold")
    f.text(16, 36, "A regular filter mixes the two at once. Xception splits them, and pays far less.",
           12.5, "serif", MUTED)

    def stack(x, y, n, w, h, step=4):
        for i in range(n - 1, -1, -1):
            t = tuple(min(255, c + 14 * i) for c in (206, 220, 236))
            f.rect(x + i * step, y + i * step, x + i * step + w, y + i * step + h,
                   fill=t, outline=MUTED, w=0.8, r=2)

    def block(x, y, w, h, t1, t2, fill=(233, 241, 252), outline=ACC):
        f.rect(x, y, x + w, y + h, fill=fill, outline=outline, w=1.2, r=3)
        f.text(x + w / 2, y + h / 2 - 8, t1, 11.5, "serif", INK, anchor="mm")
        f.text(x + w / 2, y + h / 2 + 8, t2, 10.5, "mono", MUTED, anchor="mm")

    PW, PH = 34, 44
    y = 82
    f.text(16, 62, "a regular convolution", 12.5, "serif", INK)
    stack(16, y, 4, PW, PH)
    f.text(16, y + PH + 16, "128 channels", 10.5, "mono", MUTED)
    arr(f, 74, y + PH / 2, 96, y + PH / 2, MUTED, 1.2)
    block(100, y - 2, 164, PH + 4, "one 3×3×128 filter", "space and depth at once")
    arr(f, 270, y + PH / 2, 292, y + PH / 2, MUTED, 1.2)
    stack(296, y, 1, PW, PH)
    f.text(296, y + PH + 16, "1 output map", 10.5, "mono", MUTED)
    f.text(348, y + PH / 2, "× 256 of them", 12, "serif", MUTED, anchor="lm")

    y2 = 186
    f.text(16, 166, "a separable convolution", 12.5, "serif", INK)
    stack(16, y2, 4, PW, PH)
    f.text(16, y2 + PH + 16, "128 channels", 10.5, "mono", MUTED)
    arr(f, 74, y2 + PH / 2, 92, y2 + PH / 2, MUTED, 1.2)
    block(96, y2 - 2, 134, PH + 4, "3×3, one per channel", "space only")
    arr(f, 236, y2 + PH / 2, 254, y2 + PH / 2, MUTED, 1.2)
    block(258, y2 - 2, 134, PH + 4, "1×1 over channels", "depth only",
          fill=(250, 240, 226), outline=AMBER)
    arr(f, 398, y2 + PH / 2, 416, y2 + PH / 2, MUTED, 1.2)
    stack(420, y2, 1, PW, PH)
    f.text(420, y2 + PH + 16, "1 output map", 10.5, "mono", MUTED)

    yb, BAR_L, BAR_R = 278, 118, 326
    f.text(16, yb, "regular", 12.5, "serif", INK)
    f.text(16, yb + 22, "separable", 12.5, "serif", INK)
    for i, (v, col) in enumerate([(regular, ACC), (separable, GREEN)]):
        wpx = max((BAR_R - BAR_L) * v / regular, 2)
        f.rect(BAR_L, yb + i * 22 + 2, BAR_L + wpx, yb + i * 22 + 14, fill=col, r=2)
        f.text(BAR_L + wpx + 8, yb + i * 22 + 8, "{:,} parameters".format(v), 11.5, "mono",
               INK if i == 0 else GREEN, anchor="lm")
    f.text(16, yb + 48, "Same input, same 256 output maps — %.1f× fewer weights, and it usually scores better."
           % (regular / separable), 12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  figure 13 — the squeeze-and-excitation block
# --------------------------------------------------------------------------- #
def fig_senet():
    maps = [0.82, 0.55, 0.70, 0.40, 0.65, 0.30]
    gates = [0.10, 0.95, 1.00, 0.25, 0.90, 0.15]
    W, H = 560, 268
    f = Fig(W, H)
    f.text(16, 12, "Squeeze-and-excitation: which maps matter right now", 15, "bold")
    f.text(16, 36, "A tiny side network looks only at depth — not at where things are — and turns",
           12.5, "serif", MUTED)
    f.text(16, 54, "the unhelpful feature maps down.", 12.5, "serif", MUTED)
    MW, MH, MG, Y0 = 84, 13, 6, 88

    def stack(x, vals, label):
        for i, v in enumerate(vals):
            g = int(round(236 - v * 176))
            f.rect(x, Y0 + i * (MH + MG), x + MW, Y0 + i * (MH + MG) + MH,
                   fill=(g, g + 4, g + 8), outline=LINE, w=0.7, r=2)
        f.text(x + MW / 2, Y0 + 6 * (MH + MG) + 6, label, 11.5, "serif", MUTED, anchor="ma")

    stack(16, maps, "feature maps")
    mid = Y0 + 3 * (MH + MG) - MG / 2
    BX, BW2, BH2 = 136, 168, 30
    for i, (t1, t2) in enumerate([("global average pooling", "one number per map"),
                                  ("dense + ReLU", "squeeze to a few units"),
                                  ("dense + sigmoid", "one weight per map")]):
        y = 76 + i * 44
        f.rect(BX, y, BX + BW2, y + BH2, fill=(233, 241, 252), outline=ACC, w=1.2, r=3)
        f.text(BX + BW2 / 2, y + 9, t1, 11.5, "serif", INK, anchor="mm")
        f.text(BX + BW2 / 2, y + 22, t2, 10, "mono", MUTED, anchor="mm")
        if i:
            arr(f, BX + BW2 / 2, y - 14, BX + BW2 / 2, y - 2, MUTED, 1.1)
    arr(f, 16 + MW + 4, mid, BX - 4, mid, MUTED, 1.2)
    GX = BX + BW2 + 30
    for i, g in enumerate(gates):
        f.text(GX, Y0 + i * (MH + MG) + MH / 2, "%.2f" % g, 11, "mono",
               ACC if g > 0.5 else MUTED, anchor="lm")
    f.text(GX, Y0 + 6 * (MH + MG) + 6, "weights", 11.5, "serif", MUTED)
    arr(f, BX + BW2 + 4, 76 + 2 * 44 + BH2 / 2, GX - 8, 76 + 2 * 44 + BH2 / 2, MUTED, 1.1)
    MX = GX + 48
    f.text(MX, mid, "×", 16, "serif", INK, anchor="mm")
    stack(MX + 22, [m * g for m, g in zip(maps, gates)], "recalibrated")
    f.text(16, H - 20, "Bolted onto an inception module or a residual unit, this alone won ILSVRC 2017.",
           12.5, "serif", MUTED)
    return f


# --------------------------------------------------------------------------- #
#  render everything and drop it back into the guide
# --------------------------------------------------------------------------- #
#  name in the CSS      builder            how to compress it
#  (the figures the manim scenes replaced were removed: a build that draws what no slide
#   shows is a build nobody checks)
FIGURES = [
    ("im-padding",    fig_padding,      "png"),
    ("im-fmap",       fig_filters,      "jpg"),
    ("im-equi",       fig_equivariance, "jpg"),
    ("im-ilsvrc",     fig_ilsvrc,       "png"),
    ("im-aug",        fig_augment,      "jpg"),
]


def encode(im, how):
    """Line art keeps its edges in a 32-colour PNG; photographs go to JPEG."""
    buf = io.BytesIO()
    if how == "png":
        im.quantize(colors=32, method=Image.MEDIANCUT, dither=Image.NONE).save(buf, "PNG", optimize=True)
        return "png", buf.getvalue()
    im.resize((840, round(im.height * 840 / im.width)), Image.LANCZOS).save(
        buf, "JPEG", quality=78, subsampling=1, optimize=True, progressive=True)
    return "jpeg", buf.getvalue()


def main(out_dir=os.path.join(HERE, "slides", "images")):
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for name, build, how in FIGURES:
        mime, raw = encode(build().out(), how)
        path = os.path.join(out_dir, name[3:] + (".png" if mime == "png" else ".jpg"))
        open(path, "wb").write(raw)
        total += len(raw)
        print("  %-16s %6.1f KB" % (os.path.basename(path), len(raw) / 1024))
    print("wrote %d figures, %.0f KB, to %s" % (len(FIGURES), total / 1024, out_dir))


if __name__ == "__main__":
    main()
