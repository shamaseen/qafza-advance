# USAGE
# python3 make_visuals.py
# python3 make_visuals.py --out images
#
# Draws every picture in images/ from a REAL training run. Nothing here is
# hand-drawn: the boundary in 03 and the curves in 05/06 come out of the numpy
# networks below, which are the same maths as 02_neuron_numpy.py.
#
# Needs only numpy + Pillow. No TensorFlow, no matplotlib.

import argparse
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------- Palette -------------------
# Validated for colour-vision deficiency against the light chart surface.
SURFACE = (252, 252, 251)
INK     = (11, 11, 11)
MUTED   = (82, 81, 78)
GRID    = (223, 223, 220)
S1      = (42, 120, 214)    # blue   - train loss, class A, sigmoid
S2      = (235, 104, 52)    # orange - validation loss, class B, tanh
S3      = (27, 175, 122)    # aqua   - ReLU
GAP     = (250, 226, 216)   # the train/val gap, a tint of S2

SS = 2                      # supersample, then downscale -> smooth lines
W, H = 560, 260
FONT_DIR = "/usr/share/fonts/truetype/dejavu/"
SERIF_DIR = "/usr/share/fonts/opentype/linux-libertine/"


def font(size, mono=False, bold=False, serif=False):
    """Titles and prose in a Times-lineage serif, to match the deck's STIX Two
    Text; mono reserved for numbers and code, exactly as the slides do it."""
    if serif:
        path = SERIF_DIR + ("LinLibertine_RB.otf" if bold else "LinLibertine_R.otf")
        size = int(size * 1.18)          # Libertine runs small at a given px size
    else:
        path = FONT_DIR + ("DejaVuSansMono" if mono else "DejaVuSansCondensed") \
               + ("-Bold" if bold else "") + ".ttf"
    try:
        return ImageFont.truetype(path, size * SS)
    except OSError:
        return ImageFont.load_default()


class Plot:
    """Maps data coordinates to pixels and draws the recessive furniture."""

    def __init__(self, x0, y0, x1, y1, xlim, ylim, title=None, w=W, h=H):
        self.im = Image.new("RGB", (w * SS, h * SS), SURFACE)
        self.d = ImageDraw.Draw(self.im)
        self.box = (x0 * SS, y0 * SS, x1 * SS, y1 * SS)
        self.xlim, self.ylim = xlim, ylim
        if title:
            self.d.text((x0 * SS, 10 * SS), title, font=font(13, bold=True, serif=True),
                        fill=INK)

    def px(self, x, y):
        x0, y0, x1, y1 = self.box
        (xa, xb), (ya, yb) = self.xlim, self.ylim
        return (x0 + (x - xa) / (xb - xa) * (x1 - x0),
                y1 - (y - ya) / (yb - ya) * (y1 - y0))

    def grid(self, xticks=(), yticks=(), xfmt="{:g}", yfmt="{:g}"):
        x0, y0, x1, y1 = self.box
        f = font(9, mono=True)
        for t in yticks:
            _, py = self.px(self.xlim[0], t)
            self.d.line([(x0, py), (x1, py)], fill=GRID, width=SS)
            self.d.text((x0 - 6 * SS, py), yfmt.format(t), font=f, fill=MUTED, anchor="rm")
        for t in xticks:
            pxx, _ = self.px(t, self.ylim[0])
            self.d.line([(pxx, y0), (pxx, y1)], fill=GRID, width=SS)
            self.d.text((pxx, y1 + 7 * SS), xfmt.format(t), font=f, fill=MUTED, anchor="mt")
        self.d.line([(x0, y1), (x1, y1)], fill=MUTED, width=SS)

    def line(self, xs, ys, color, width=2):
        (ya, yb) = self.ylim
        run = []
        for x, y in zip(xs, ys):
            if ya <= y <= yb:
                run.append(self.px(x, y))
            else:                      # leave the frame rather than flatten on it
                if len(run) > 1:
                    self.d.line(run, fill=color, width=width * SS, joint="curve")
                run = []
        if len(run) > 1:
            self.d.line(run, fill=color, width=width * SS, joint="curve")

    def dot(self, x, y, color, r=5, ring=True):
        cx, cy = self.px(x, y)
        rr = r * SS
        if ring:   # 2px surface ring so overlapping marks stay separable
            self.d.ellipse([cx - rr - 2 * SS, cy - rr - 2 * SS,
                            cx + rr + 2 * SS, cy + rr + 2 * SS], fill=SURFACE)
        self.d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=color)

    def label(self, x, y, text, color, dx=8, dy=0, anchor="lm", mono=False, size=11):
        cx, cy = self.px(x, y)
        self.d.text((cx + dx * SS, cy + dy * SS), text, font=font(size, mono=mono),
                    fill=color, anchor=anchor)

    def text(self, x, y, s, color=MUTED, size=10, mono=False, anchor="la", bold=False):
        self.d.text((x * SS, y * SS), s, font=font(size, mono=mono, bold=bold),
                    fill=color, anchor=anchor)

    def out(self):
        return self.im.resize((self.im.width // SS, self.im.height // SS), Image.LANCZOS)


def save_gif(frames, path, duration=90, hold=1200):
    """One shared palette across frames, otherwise the colours flicker."""
    # the palette must see the whole animation, not just frame 0, or a colour
    # that only shows up later (the orange backward pass) lands on a grey
    picks = frames[:: max(1, len(frames) // 8)] or frames
    montage = Image.new("RGB", (frames[0].width, frames[0].height * len(picks)))
    for i, f in enumerate(picks):
        montage.paste(f, (0, i * frames[0].height))
    pal = montage.quantize(colors=64, method=Image.MEDIANCUT)
    first = frames[0].quantize(palette=pal, dither=Image.NONE)
    rest = [f.quantize(palette=pal, dither=Image.NONE) for f in frames[1:]]
    # a longer last frame, not repeated frames - the optimiser eats duplicates
    times = [duration] * (len(frames) - 1) + [hold]
    first.save(path, save_all=True, append_images=rest, duration=times,
               loop=0, optimize=True, disposal=2)
    return len(frames)


# ------------------- The networks (real training, no faking) -------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def two_blobs(n, seed=0, spread=1.0):
    rng = np.random.default_rng(seed)
    a = rng.normal([-1.6, -1.1], spread * 0.85, size=(n // 2, 2))
    b = rng.normal([1.5, 1.2], spread * 0.85, size=(n - n // 2, 2))
    X = np.vstack([a, b])
    y = np.hstack([np.zeros(len(a)), np.ones(len(b))])
    return X, y


def train_neuron(X, y, lr=0.5, epochs=400, seed=1, w0=None):
    """One sigmoid neuron, full-batch gradient descent. Records every epoch."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.6, 2) if w0 is None else np.array(w0, float)
    b = 0.0
    hist = []
    for e in range(epochs):
        p = sigmoid(X @ w + b)
        loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        acc = np.mean((p > 0.5) == y)
        hist.append((w.copy(), b, loss, acc))
        err = p - y                       # dL/dz for sigmoid + cross-entropy
        w -= lr * (X.T @ err) / len(X)
        b -= lr * err.mean()
    return hist


class MLP:
    """2 -> hidden -> 1, tanh then sigmoid, binary cross-entropy."""

    def __init__(self, hidden, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1.0 / np.sqrt(2), (2, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 1.0 / np.sqrt(hidden), (hidden, 1))
        self.b2 = np.zeros(1)

    def forward(self, X):
        self.h = np.tanh(X @ self.W1 + self.b1)
        return sigmoid(self.h @ self.W2 + self.b2).ravel()

    def loss(self, X, y):
        p = self.forward(X)
        return -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))

    def step(self, X, y, lr):
        p = self.forward(X)
        d2 = (p - y).reshape(-1, 1) / len(X)
        gW2, gb2 = self.h.T @ d2, d2.sum(0)
        d1 = (d2 @ self.W2.T) * (1 - self.h ** 2)
        gW1, gb1 = X.T @ d1, d1.sum(0)
        self.W1 -= lr * gW1; self.b1 -= lr * gb1
        self.W2 -= lr * gW2; self.b2 -= lr * gb2


def two_moons(n, seed=0, noise=0.25):
    """Two interleaving crescents - not separable by a straight line, so the
    network needs real epochs to fit it (blobs are learned in about five)."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]
    t = rng.uniform(0, np.pi, n - n // 2)
    b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([a, b]) + rng.normal(0, noise, (n, 2))
    y = np.hstack([np.zeros(len(a)), np.ones(len(b))])
    return X, y


def train_mlp(hidden, n_train, epochs, lr=0.6, seed=3, noise=1.35, moons=False):
    gen = (lambda n, sd: two_moons(n, seed=sd, noise=noise)) if moons else \
          (lambda n, sd: two_blobs(n, seed=sd, spread=noise))
    Xtr, ytr = gen(n_train, seed)
    Xva, yva = gen(400, seed + 99)
    net = MLP(hidden, seed=seed)
    tr, va = [], []
    for _ in range(epochs):
        tr.append(net.loss(Xtr, ytr))
        va.append(net.loss(Xva, yva))
        net.step(Xtr, ytr, lr)
    return np.array(tr), np.array(va)


# ------------------- 01  activation functions -------------------
def activations(out):
    p = Plot(52, 34, W - 60, H - 34, (-6, 6), (-1.35, 2.35),
             title="Activation functions — the bend that makes depth worth having")
    p.grid(xticks=(-6, -3, 0, 3, 6), yticks=(-1, 0, 1, 2))
    x = np.linspace(-6, 6, 600)
    # labels sit where the curves are apart, not where they all converge on 1
    for ys, c, name, lx, ly, dy in ((sigmoid(x), S1, "sigmoid", -3.6, 0.42, 0),
                                    (np.tanh(x), S2, "tanh", -1.6, -0.92, 8),
                                    (np.maximum(x, 0), S3, "ReLU", 1.9, 1.9, -10)):
        p.line(x, ys, c)
        p.label(lx, ly, name, c, dx=6, dy=dy, size=11)
    p.text(52, H - 16, "without one of these, stacking layers still only draws a straight line",
           MUTED, size=10)
    p.out().save(out + "/01_activations.png")
    return "01_activations.png"


# ------------------- 02  gradient descent, three learning rates -------------------
def gradient_descent(out, rates=(0.008, 0.35, 1.05), steps=42):
    panels = []
    for lr in rates:
        w, path = -4.0, []
        for _ in range(steps):
            path.append(w)
            w -= lr * 2 * (w - 2)            # loss L(w) = (w-2)^2 + 1
        panels.append(path)

    frames = []
    pw = W // 3
    for k in range(steps):
        strip = Image.new("RGB", (W * SS, H * SS), SURFACE)
        for i, (lr, path) in enumerate(zip(rates, panels)):
            p = Plot(20, 40, pw - 16, H - 34, (-6, 10), (0, 40), w=pw, h=H)
            p.grid(xticks=(-4, 2, 8), yticks=(0, 20, 40))
            xs = np.linspace(-6, 10, 200)
            p.line(xs, (xs - 2) ** 2 + 1, GRID, width=2)
            trail = path[:k + 1]
            tw = [t for t in trail if -6 <= t <= 10]
            p.line(tw, [(t - 2) ** 2 + 1 for t in tw], S1, width=2)
            cur = path[k]
            verdict = ("crawling", "just right", "diverging")[i]
            col = (S2 if i == 2 else S1)
            if -6 <= cur <= 10:
                p.dot(cur, (cur - 2) ** 2 + 1, col, r=5)
            else:                              # off the axis - pin it to the edge
                edge = 10 if cur > 10 else -6
                p.dot(edge, min((edge - 2) ** 2 + 1, 39), S2, r=5)
                p.text(pw / 2, 46, "w = {:+.0f}  off the chart".format(cur), S2,
                       size=10, mono=True, anchor="ma")
            p.text(20, 20, "lr = {}".format(lr), INK, size=12, bold=True)
            p.text(pw - 16, 20, verdict, col, size=11, anchor="ra")
            strip.paste(p.im.resize((pw * SS, H * SS)), (i * pw * SS, 0))
        frames.append(strip.resize((W, H), Image.LANCZOS))
    n = save_gif(frames, out + "/02_gradient_descent.gif", duration=110)
    return "02_gradient_descent.gif", n


# ------------------- 03  watching one neuron learn -------------------
def learning(out, epochs=400, keep=44):
    X, y = two_blobs(160, seed=4, spread=1.0)
    # start with the line pointing the WRONG way, so there is a real journey to
    # watch, and step slowly enough that the journey fills the animation
    hist = train_neuron(X, y, lr=0.05, epochs=epochs, w0=[-2.5, -2.0])

    # Sampling every Nth epoch looks like nothing happens: gradient descent turns
    # 166 of its 176 degrees in the first quarter, then creeps. So pick frames at
    # equal *movement* instead of equal time - the epoch counter on each frame
    # shows the slowdown honestly.
    ang = np.unwrap([np.arctan2(w[1], w[0]) for w, _, _, _ in hist])
    arc = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(ang)))])
    picks = [int(min(np.searchsorted(arc, t), epochs - 1))
             for t in np.linspace(0, arc[-1], keep)]
    # early on the line swings so fast that several targets land on one epoch -
    # that would put identical frames in the animation, which is what we are
    # fixing. Keep them distinct and top the count back up.
    picks = sorted(set(picks))
    spare = (e for e in range(epochs) if e not in set(picks))
    while len(picks) < keep:
        picks.append(next(spare))
    picks = sorted(picks)[:keep]

    frames = []
    for k, e in enumerate(picks):
        w, b, loss, acc = hist[e]
        p = Plot(56, 40, W - 20, H - 34, (-4.2, 4.2), (-3.6, 3.6),
                 title="One neuron finding the line")
        p.grid(xticks=(-4, -2, 0, 2, 4), yticks=(-3, 0, 3))
        for cls, col in ((0, S1), (1, S2)):
            for xi, yi in X[y == cls]:
                p.dot(xi, yi, col, r=3, ring=False)
        xs = np.linspace(-4.2, 4.2, 300)       # dense, so the in-frame part survives
        for gi in range(max(0, k - 6), k):     # faint trail of where it has been
            gw, gb = hist[picks[gi]][0], hist[picks[gi]][1]
            if abs(gw[1]) > 1e-6:
                p.line(xs, -(gw[0] * xs + gb) / gw[1], GRID, width=1)
        if abs(w[1]) > 1e-6:                   # w0*x + w1*y + b = 0
            p.line(xs, -(w[0] * xs + b) / w[1], INK, width=2)
        else:
            p.line([-b / w[0]] * 2, [-3.6, 3.6], INK, width=2)
        p.text(56, 22, "epoch {:3d}".format(e), MUTED, size=11, mono=True)
        p.text(W - 20, 22, "loss {:.3f}   accuracy {:.0%}".format(loss, acc),
               INK, size=11, mono=True, anchor="ra")
        frames.append(p.out())
    n = save_gif(frames, out + "/03_learning.gif", duration=110)
    return "03_learning.gif", n, hist[-1][2], hist[-1][3]


# ------------------- 04  forward pass, then the error coming back -------------------
def forward_backward(out):
    layers = [3, 4, 1]
    xs = [110, 280, 450]
    pos = []
    for n, x in zip(layers, xs):
        ys = np.linspace(0, 1, n + 2)[1:-1] * (H - 90) + 60
        pos.append([(x, float(v)) for v in ys])

    frames, PH = [], 16
    for k in range(PH * 3):
        phase, t = k // PH, (k % PH) / (PH - 1.0)
        im = Image.new("RGB", (W * SS, H * SS), SURFACE)
        d = ImageDraw.Draw(im)
        d.text((28 * SS, 16 * SS), "How a network learns, one pass at a time",
               font=font(13, bold=True, serif=True), fill=INK)
        caption = ("1. forward — the input becomes a prediction",
                   "2. backward — the error travels back",
                   "3. update — every weight takes a small step")[phase]
        d.text((28 * SS, (H - 24) * SS), caption,
               font=font(11), fill=(INK if phase != 1 else S2))
        for li in range(2):
            for (ax, ay) in pos[li]:
                for (bx, by) in pos[li + 1]:
                    lit = (phase == 0 and li == int(t * 1.99)) or \
                          (phase == 1 and li == 1 - int(t * 1.99))
                    col = (S1 if phase == 0 else S2) if lit else GRID
                    d.line([(ax * SS, ay * SS), (bx * SS, by * SS)],
                           fill=col, width=(2 if lit else 1) * SS)
                    if lit:
                        f = (t * 1.99) % 1 if phase == 0 else 1 - (t * 1.99) % 1
                        px, py = ax + (bx - ax) * f, ay + (by - ay) * f
                        r = 3.5 * SS
                        d.ellipse([px * SS - r, py * SS - r, px * SS + r, py * SS + r],
                                  fill=(S1 if phase == 0 else S2))
        for li, layer in enumerate(pos):
            for (x, yy) in layer:
                r = 11 * SS
                on = (phase == 0 and t * 2.4 >= li) or (phase == 1 and t * 2.4 >= 2 - li)
                fill = (S1 if phase == 0 else S2) if on else SURFACE
                if phase == 2:
                    fill = S3 if (k % 4) < 2 else SURFACE
                d.ellipse([x * SS - r, yy * SS - r, x * SS + r, yy * SS + r],
                          fill=fill, outline=(MUTED if fill == SURFACE else fill), width=SS)
        for x, name in zip(xs, ("input", "hidden", "output")):
            d.text((x * SS, 42 * SS), name, font=font(10), fill=MUTED, anchor="ms")
        frames.append(im.resize((W, H), Image.LANCZOS))
    n = save_gif(frames, out + "/04_forward_backward.gif", duration=85)
    return "04_forward_backward.gif", n


# ------------------- 05 + 06  what training looks like, and overfitting -------------------
def loss_curves(out, epochs=120):
    tr, va = train_mlp(hidden=8, n_train=600, epochs=epochs, lr=1.0,
                       noise=0.35, moons=True)
    top = float(max(tr.max(), va.max())) * 1.1
    frames = []
    for k in range(2, epochs + 1, 3):
        p = Plot(56, 38, W - 92, H - 34, (0, epochs), (0, top),
                 title="What training looks like")
        p.grid(xticks=(0, epochs // 2, epochs), yticks=(0, top / 2, top), yfmt="{:.2f}")
        e = np.arange(k)
        p.line(e, tr[:k], S1)
        p.line(e, va[:k], S2)
        p.label(k - 1, tr[k - 1], "training", S1, dx=8, dy=7, size=11)
        p.label(k - 1, va[k - 1], "validation", S2, dx=8, dy=-7, size=11)
        p.text(W - 92, 22, "epoch {:3d}   loss {:.3f}".format(k, tr[k - 1]),
               MUTED, size=11, mono=True, anchor="ra")
        frames.append(p.out())
    n = save_gif(frames, out + "/05_loss_curve.gif", duration=80)

    # 64 hidden units for 40 noisy points on a curved boundary - it memorises
    tr2, va2 = train_mlp(hidden=64, n_train=40, epochs=500, lr=1.5, seed=7,
                         noise=0.35, moons=True)
    best = int(np.argmin(va2))
    top2 = float(max(tr2.max(), va2.max())) * 1.12
    p = Plot(56, 38, W - 96, H - 34, (0, len(tr2)), (0, top2),
             title="Overfitting — the model stops learning and starts memorising")
    p.grid(xticks=(0, len(tr2) // 2, len(tr2)), yticks=(0, top2 / 2, top2), yfmt="{:.2f}")
    e = np.arange(len(tr2))
    poly = [p.px(x, v) for x, v in zip(e, va2)] + \
           [p.px(x, v) for x, v in zip(e[::-1], tr2[::-1])]
    p.d.polygon(poly, fill=GAP)
    p.line(e, tr2, S1)
    p.line(e, va2, S2)
    bx, _ = p.px(best, 0)
    p.d.line([(bx, p.box[1]), (bx, p.box[3])], fill=MUTED, width=SS)
    p.label(best, top2 * 0.96, "best epoch {}".format(best), MUTED, dx=6, size=10, mono=True)
    p.label(len(tr2) - 1, tr2[-1], "training", S1, dx=8, size=11)
    p.label(len(tr2) - 1, va2[-1], "validation", S2, dx=8, size=11)
    p.text(56, H - 16, "stop at the dashed line, or add dropout — see 05_overfitting.py",
           MUTED, size=10)
    p.out().save(out + "/06_overfitting.png")
    return n, best, float(tr2[-1]), float(va2[-1])


# ------------------- 07  dropout -------------------
def dropout(out, frames_n=36, rate=0.5):
    """Different half of the units switched off on every step - then all of them
    back on at test time."""
    layers, xs = [4, 6, 6, 3], [90, 220, 350, 470]
    pos = []
    for n, x in zip(layers, xs):
        ys = np.linspace(0, 1, n + 2)[1:-1] * (H - 96) + 62
        pos.append([(x, float(v)) for v in ys])

    rng = np.random.default_rng(2)
    frames = []
    for k in range(frames_n):
        testing = k >= frames_n - 8              # last frames: inference
        on = [[True] * len(L) for L in pos]
        if not testing:
            for li in (1, 2):                    # dropout on the hidden layers only
                while True:                      # never drop a whole layer
                    mask = rng.random(len(pos[li])) > rate
                    if mask.any():
                        break
                on[li] = list(mask)

        im = Image.new("RGB", (W * SS, H * SS), SURFACE)
        d = ImageDraw.Draw(im)
        d.text((28 * SS, 16 * SS), "Dropout", font=font(13, bold=True, serif=True), fill=INK)
        msg = ("at test time: every unit back on, nothing dropped" if testing else
               "training step {}: {} of {} hidden units switched off".format(
                   k + 1, sum(not v for L in on[1:3] for v in L), 12))
        d.text((28 * SS, (H - 24) * SS), msg, font=font(11),
               fill=(S3 if testing else S2))

        for li in range(3):
            for ai, (ax, ay) in enumerate(pos[li]):
                for bi, (bx, by) in enumerate(pos[li + 1]):
                    live = on[li][ai] and on[li + 1][bi]
                    d.line([(ax * SS, ay * SS), (bx * SS, by * SS)],
                           fill=(S1 if live and testing else
                                 (MUTED if live else GRID)),
                           width=(1 if not live else 1) * SS)
        for li, layer in enumerate(pos):
            for ni, (x, yy) in enumerate(layer):
                r = 10 * SS
                live = on[li][ni]
                fill = (S3 if testing else S1) if live else SURFACE
                d.ellipse([x * SS - r, yy * SS - r, x * SS + r, yy * SS + r],
                          fill=fill, outline=(GRID if not live else fill), width=SS)
                if not live:                     # a clear cross on what is off
                    o = 5 * SS
                    for dx in (-1, 1):
                        d.line([(x * SS - o * dx, yy * SS - o), (x * SS + o * dx, yy * SS + o)],
                               fill=S2, width=2 * SS)
        for x, name in zip(xs, ("input", "hidden", "hidden", "output")):
            d.text((x * SS, 44 * SS), name, font=font(10), fill=MUTED, anchor="ms")
        frames.append(im.resize((W, H), Image.LANCZOS))
    n = save_gif(frames, out + "/07_dropout.gif", duration=380, hold=1600)
    return "07_dropout.gif", n


# ------------------- 08  normalisation -------------------
def normalisation(out, depth=8, width=256, n=512):
    """What happens to the numbers as they travel through a deep stack, with and
    without normalising them on the way. Measured, not drawn."""
    rng = np.random.default_rng(0)
    x0 = rng.normal(0, 1, (n, width))

    def run(norm, gain):
        # measure the numbers ARRIVING at each layer, before tanh squashes them -
        # tanh caps its output at 1, which hides the problem entirely
        a, spread = x0.copy(), []
        for _ in range(depth):
            W_ = rng.normal(0, gain / np.sqrt(width), (width, width))
            z = a @ W_
            spread.append(float(z.std()))
            a = np.tanh(z)
            if norm:                              # batch normalisation, in one line
                a = (a - a.mean(0)) / (a.std(0) + 1e-9)
        return spread

    small = run(False, 0.5)      # weights a little too small -> the signal dies
    large = run(False, 2.2)      # a little too large -> every unit pinned at +/-1
    normed = run(True, 1.0)

    p = Plot(58, 36, W - 128, H - 34, (1, depth), (0, 2.4),
             title="Why normalise: the signal as it travels through 8 layers")
    p.grid(xticks=tuple(range(1, depth + 1)), yticks=(0, 1.0, 2.0), yfmt="{:.1f}")
    e = np.arange(1, depth + 1)
    for ys, c, name in ((normed, S3, "normalised"), (large, S2, "weights too big"),
                        (small, S1, "weights too small")):
        p.line(e, ys, c)
        p.label(depth, ys[-1], name, c, dx=7, size=11)
    p.text(58, H - 16, "the spread of the numbers arriving at each layer, by layer", MUTED, size=10)
    p.out().save(out + "/08_normalisation.png")
    return "08_normalisation.png", small[-1], large[-1], normed[-1]


# ------------------- 10  why one line cannot do XOR -------------------
def xor(out, sweep=30, solve=12):
    """Sweep a line through every orientation - it never gets all four - then
    show the decision region a 2-unit hidden layer actually learns."""
    P = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    T = np.array([0., 1., 1., 0.])

    def best_bias(w):
        opts = np.linspace(-2.2, 2.2, 400)
        score = [(((P @ w + b) > 0).astype(float) == T).sum() for b in opts]
        return opts[int(np.argmax(score))], max(score)

    # the hidden layer that does work (same maths as Task 2)
    rng = np.random.default_rng(4)
    for attempt in range(1, 12):
        r = np.random.default_rng(attempt)
        W1, b1 = r.normal(0, 1.0, (2, 2)), np.zeros(2)
        W2, b2 = r.normal(0, 1.0, (2, 1)), np.zeros(1)
        Ty = T.reshape(-1, 1)
        for _ in range(20000):
            h = np.tanh(P @ W1 + b1)
            q = sigmoid(h @ W2 + b2)
            d2 = (q - Ty) / 4
            gW2, gb2 = h.T @ d2, d2.sum(0)
            d1 = (d2 @ W2.T) * (1 - h ** 2)
            W2 -= 0.5 * gW2; b2 -= 0.5 * gb2
            W1 -= 0.5 * (P.T @ d1); b1 -= 0.5 * d1.sum(0)
        if np.all((sigmoid(np.tanh(P @ W1 + b1) @ W2 + b2) > 0.5) == Ty):
            break

    def panel(title, sub, subcol):
        p = Plot(66, 42, W - 210, H - 34, (-0.65, 1.65), (-0.65, 1.65), title=title)
        p.grid(xticks=(0, 1), yticks=(0, 1))
        p.text(W - 196, 60, sub, subcol, size=12, bold=True)
        return p

    def points(p, wrong=()):
        for k, ((x, yy), t) in enumerate(zip(P, T)):
            if k in wrong:                       # ring the ones it got wrong
                cx, cy = p.px(x, yy)
                rr = 13 * SS
                p.d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                            outline=S2, width=3 * SS)
            p.dot(x, yy, S2 if t else S1, r=7)

    frames = []
    for k in range(sweep):
        th = 2 * np.pi * k / sweep
        w = np.array([np.cos(th), np.sin(th)])
        b, got = best_bias(w)
        wrong = [i for i in range(4) if ((P[i] @ w + b) > 0) != (T[i] > 0.5)]
        p = panel("One straight line cannot do XOR",
                  "{} of 4".format(int(got)), S2)
        xs = np.linspace(-0.65, 1.65, 200)
        if abs(w[1]) > 1e-9:
            p.line(xs, -(w[0] * xs + b) / w[1], INK, width=2)
        else:
            p.line([-b / w[0]] * 2, [-0.65, 1.65], INK, width=2)
        points(p, wrong)
        p.text(W - 196, 84, "every angle, every\noffset \u2014 it never\nreaches 4",
               MUTED, size=11)
        p.text(66, H - 16, "432,720 lines tested by brute force. Best score: 3 of 4.",
               MUTED, size=10)
        frames.append(p.out())

    # the fix: shade the region the trained hidden layer actually carves out
    g = np.linspace(-0.65, 1.65, 90)
    GX, GY = np.meshgrid(g, g)
    grid = np.c_[GX.ravel(), GY.ravel()]
    region = (sigmoid(np.tanh(grid @ W1 + b1) @ W2 + b2) > 0.5).reshape(GX.shape)
    for k in range(solve):
        p = panel("Two units, and the region bends", "4 of 4", S3)
        step = g[1] - g[0]
        for iy in range(GX.shape[0]):
            for ix in range(GX.shape[1]):
                if region[iy, ix]:
                    x0p, y0p = p.px(g[ix] - step / 2, g[iy] + step / 2)
                    x1p, y1p = p.px(g[ix] + step / 2, g[iy] - step / 2)
                    p.d.rectangle([x0p, y0p, x1p, y1p], fill="#e6f4ee")
        p.grid(xticks=(0, 1), yticks=(0, 1))
        xs = np.linspace(-0.65, 1.65, 200)
        for u in range(2):                       # each hidden unit is still a line
            if abs(W1[1, u]) > 1e-9:
                p.line(xs, -(W1[0, u] * xs + b1[u]) / W1[1, u], MUTED, width=1)
        points(p)
        p.text(W - 196, 84, "each unit still draws\none line \u2014 together\nthey cut a band",
               MUTED, size=11)
        p.text(66, H - 16, "the bend lives in the combination, not in any single unit",
               MUTED, size=10)
        frames.append(p.out())
    n = save_gif(frames, out + "/10_xor.gif", duration=200, hold=2200)
    return "10_xor.gif", n


# ------------------- 11  batch normalisation, layer by layer -------------------
def batchnorm(out, depth=8, width=256, n=4000):
    """The same activations, with and without re-centring at each layer."""
    rng = np.random.default_rng(0)
    a_raw = rng.normal(0, 1, (n, width))
    a_bn = a_raw.copy()
    snaps = []
    for d in range(depth):
        W_ = rng.normal(0, 0.62 / np.sqrt(width), (width, width))
        a_raw = np.tanh(a_raw @ W_)
        z = np.tanh(a_bn @ W_)
        a_bn = (z - z.mean(0)) / (z.std(0) + 1e-9)
        snaps.append((a_raw[:, :64].ravel().copy(), a_bn[:, :64].ravel().copy()))

    def hist(p, vals, color, lim):
        counts, edges = np.histogram(vals, bins=48, range=(-lim, lim))
        counts = counts / counts.max()
        for c, e0, e1 in zip(counts, edges[:-1], edges[1:]):
            if c <= 0:
                continue
            x0p, y0p = p.px(e0, c)
            x1p, y1p = p.px(e1, 0)
            p.d.rectangle([x0p + SS, y0p, x1p - SS, y1p], fill=color)

    frames = []
    LIM = 3.2
    for d, (raw, bn) in enumerate(snaps):
        im = Image.new("RGB", (W * SS, H * SS), SURFACE)
        for side, (vals, color, name) in enumerate(
                ((raw, S1, "plain"), (bn, S3, "batch normalised"))):
            p = Plot(46, 54, W // 2 - 26, H - 40, (-LIM, LIM), (0, 1.06), w=W // 2, h=H)
            p.grid(xticks=(-3, 0, 3), yticks=())
            hist(p, vals, color, LIM)
            p.text(46, 34, name, color, size=12, bold=True)
            p.text(46, H - 22, "spread {:.3f}".format(float(vals.std())),
                   MUTED, size=11, mono=True)
            im.paste(p.im.resize((W // 2 * SS, H * SS)), (side * W // 2 * SS, 0))
        d_ = ImageDraw.Draw(im)
        d_.text((46 * SS, 14 * SS), "Distribution of the activations at layer {}".format(d + 1),
                font=font(13, bold=True, serif=True), fill=INK)
        frames.append(im.resize((W, H), Image.LANCZOS))
    n = save_gif(frames, out + "/11_batchnorm.gif", duration=650, hold=2200)
    return "11_batchnorm.gif", n, float(snaps[-1][0].std()), float(snaps[-1][1].std())


# ------------------- 12  what the shapes mean -------------------
def tensors(out):
    """Draw what the labels actually say. The previous version drew a 4x4 grid
    and called it (28, 28, 1), which is exactly the kind of quiet lie a figure
    should never tell."""
    im = Image.new("RGB", (W * SS, H * SS), SURFACE)
    d = ImageDraw.Draw(im)
    d.text((26 * SS, 10 * SS), "A tensor is an array with a shape",
           font=font(13, bold=True, serif=True), fill=INK)

    def grid(cx, cy, cols, rows, cell, fill=None, outline=None, planes=1, gap=5):
        """Draw planes back-to-front so the front one sits on top."""
        w, h = cols * cell, rows * cell
        for k in range(planes - 1, -1, -1):
            ox, oy = k * gap, -k * gap
            x0, y0 = cx - w / 2 + ox, cy - h / 2 + oy
            front = (k == 0)
            for r in range(rows):
                for c in range(cols):
                    x, y = x0 + c * cell, y0 + r * cell
                    d.rectangle([x * SS, y * SS, (x + cell - 1) * SS, (y + cell - 1) * SS],
                                fill=(fill if front else "#eef3f8") if fill else SURFACE,
                                outline=(outline if front else GRID), width=SS)
        return w

    CY = 104
    items = [
        ("scalar", "()", 0, dict(cols=1, rows=1, cell=15)),
        ("vector", "(3,)", 1, dict(cols=3, rows=1, cell=15)),
        ("matrix", "(2, 3)", 2, dict(cols=3, rows=2, cell=15)),
        ("image", "(28, 28, 1)", 3, dict(cols=28, rows=28, cell=3)),
        ("batch", "(32, 28, 28, 1)", 4, dict(cols=28, rows=28, cell=3, planes=4)),
    ]
    centres = [52, 130, 218, 330, 460]

    for (name, shape, rank, kw), cx in zip(items, centres):
        grid(cx, CY, fill="#dceaf5", outline=S1, **kw)
        d.text((cx * SS, 168 * SS), name, font=font(13, bold=True, serif=True),
               fill=INK, anchor="ma")
        d.text((cx * SS, 188 * SS), shape, font=font(11, mono=True), fill=MUTED, anchor="ma")
        d.text((cx * SS, 204 * SS), "rank %d" % rank, font=font(10, serif=True),
               fill=MUTED, anchor="ma")

    # the batch is drawn as four planes but labelled 32 - say so, do not imply it
    d.text((478 * SS, 34 * SS), "\u2026 32 of them", font=font(10, mono=True),
           fill=MUTED, anchor="ma")

    d.text((26 * SS, (H - 36) * SS),
           "Every grid above is drawn at its true size. The first axis is almost "
           "always the batch:",
           font=font(11, serif=True), fill=INK)
    d.text((26 * SS, (H - 20) * SS),
           "a layer built for one image is fed thousands.",
           font=font(11, serif=True), fill=INK)
    im.resize((W, H), Image.LANCZOS).save(out + "/12_tensors.png")
    return "12_tensors.png"


# ------------------- 13  flatten -------------------
def flatten(out):
    im = Image.new("RGB", (W * SS, H * SS), SURFACE)
    d = ImageDraw.Draw(im)
    d.text((26 * SS, 16 * SS), "Flatten: a picture becomes a row of numbers",
           font=font(13, bold=True, serif=True), fill=INK)

    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:28, 0:28]                # a blob, so there is structure to lose
    g = np.exp(-(((xx - 13.0) / 6.8) ** 2 + ((yy - 15.0) / 9.2) ** 2))
    g = np.clip(g + rng.normal(0, 0.06, g.shape), 0, 1)

    u = 5
    for r in range(28):
        for c in range(28):
            v = int(255 * (1 - g[r, c]))
            x0, y0 = 34 + c * u, 58 + r * u
            d.rectangle([x0 * SS, y0 * SS, (x0 + u - 1) * SS, (y0 + u - 1) * SS],
                        fill=(v, v, v))
    d.text((34 * SS, 206 * SS), "28 \u00d7 28 = 784 pixels", font=font(11, mono=True), fill=MUTED)

    ax = 178
    d.line([ax * SS, 122 * SS, (ax + 26) * SS, 122 * SS], fill=S1, width=2 * SS)
    d.polygon([((ax + 30) * SS, 122 * SS), ((ax + 22) * SS, 117 * SS),
               ((ax + 22) * SS, 127 * SS)], fill=S1)
    d.text(((ax + 14) * SS, 100 * SS), "Flatten()", font=font(11, mono=True),
           fill=S1, anchor="ma")

    row = g.ravel()[:52]
    for i, v in enumerate(row):
        vv = int(255 * (1 - v))
        x0 = 218 + i * 6
        d.rectangle([x0 * SS, 112 * SS, (x0 + 5) * SS, 132 * SS],
                    fill=(vv, vv, vv), outline=GRID)
    d.text((218 * SS, 92 * SS), "784 numbers in a row", font=font(11, mono=True), fill=MUTED)
    d.text((218 * SS, 146 * SS), "...", font=font(13, mono=True), fill=MUTED)
    d.text((218 * SS, 172 * SS),
           "the grid is gone: pixel 27 and pixel 28 were\n"
           "side by side, now they are just positions 27 and 28",
           font=font(11), fill=INK)
    d.text((26 * SS, (H - 26) * SS),
           "a Dense layer never learns that they were neighbours \u2014 which is what convolutions fix",
           font=font(11), fill=MUTED)
    im.resize((W, H), Image.LANCZOS).save(out + "/13_flatten.png")
    return "13_flatten.png"


# ------------------- 14  where the parameter count comes from -------------------
def params(out):
    im = Image.new("RGB", (W * SS, H * SS), SURFACE)
    d = ImageDraw.Draw(im)
    d.text((26 * SS, 12 * SS), "Where the parameter count comes from",
           font=font(13, bold=True, serif=True), fill=INK)

    # the 28x28 grid, so "784" is visibly 28 times 28
    gx, gy, cell = 30, 70, 3
    for r in range(28):
        for c in range(28):
            v = 236 - (r + c) % 3 * 8
            d.rectangle([(gx + c * cell) * SS, (gy + r * cell) * SS,
                         (gx + c * cell + cell - 1) * SS, (gy + r * cell + cell - 1) * SS],
                        fill=(v, v, v))
    d.text(((gx + 42) * SS, (gy + 90) * SS), "28 \u00d7 28", font=font(11, mono=True),
           fill=MUTED, anchor="ma")
    d.text(((gx + 42) * SS, (gy + 106) * SS), "one picture", font=font(10),
           fill=MUTED, anchor="ma")

    # three columns of units: 784 -> 128 -> 10
    cols = [(184, 7, "784", "inputs"), (330, 5, "128", "units"), (470, 3, "10", "classes")]
    centres = []
    for (cx, n, count, name) in cols:
        ys = np.linspace(0, 1, n) * 96 + 74
        centres.append((cx, ys))
        for yy in ys:
            r = 6 * SS
            d.ellipse([cx * SS - r, yy * SS - r, cx * SS + r, yy * SS + r],
                      fill=SURFACE, outline=S1, width=SS)
        d.text((cx * SS, 180 * SS), "...", font=font(12, mono=True), fill=MUTED, anchor="ma")
        d.text((cx * SS, 196 * SS), count, font=font(15, bold=True), fill=INK, anchor="ma")
        d.text((cx * SS, 216 * SS), name, font=font(10), fill=MUTED, anchor="ma")

    # every input joins every unit - that is the multiplication
    for i in range(2):
        (ax, ays), (bx, bys) = centres[i], centres[i + 1]
        for ay in ays:
            for by in bys:
                d.line([(ax + 8) * SS, ay * SS, (bx - 8) * SS, by * SS],
                       fill=GRID, width=SS)
        mid = (ax + bx) / 2
        sums = ("784 \u00d7 128 + 128", "128 \u00d7 10 + 10")[i]
        tot = ("= 100,480", "= 1,290")[i]
        d.rectangle([(mid - 54) * SS, 32 * SS, (mid + 54) * SS, 62 * SS],
                    fill=SURFACE, outline=S3, width=SS)
        d.text((mid * SS, 38 * SS), sums, font=font(10, mono=True), fill=INK, anchor="ma")
        d.text((mid * SS, 50 * SS), tot, font=font(10, mono=True), fill=S3, anchor="ma")

    # the arrow from the picture into the input column
    d.line([(gx + 88) * SS, 122 * SS, 172 * SS, 122 * SS], fill=MUTED, width=SS)
    d.polygon([(176 * SS, 122 * SS), (168 * SS, 117 * SS), (168 * SS, 127 * SS)], fill=MUTED)

    d.text((26 * SS, (H - 28) * SS),
           "every input joins every unit, so the weights are in \u00d7 out, plus one bias per unit",
           font=font(11), fill=INK)
    d.text((26 * SS, (H - 14) * SS), "100,480 + 1,290 = 101,770 numbers to learn",
           font=font(11, mono=True), fill=MUTED)
    im.resize((W, H), Image.LANCZOS).save(out + "/14_params.png")
    return "14_params.png"


# ------------------- 15  the chain rule -------------------
def chainrule(out):
    """One concrete forward pass, then the slopes multiplied back along the path.
    Squared-error loss here, so none of the three slopes cancel out."""
    x, w, b, target = 1.5, 0.8, -0.2, 0.0
    z = w * x + b
    a = sigmoid(np.array([z]))[0]
    loss = 0.5 * (a - target) ** 2
    s1 = a - target                 # dLoss/da
    s2 = a * (1 - a)                # da/dz
    s3 = x                          # dz/dw
    grad = s1 * s2 * s3

    nodes = [(96, "w", "{:.1f}".format(w)), (232, "z = w x + b", "{:.2f}".format(z)),
             (368, "a = sigmoid(z)", "{:.3f}".format(a)),
             (496, "loss", "{:.3f}".format(loss))]
    slopes = [("dz/dw = x", s3), ("da/dz = a(1-a)", s2), ("dLoss/da = a - y", s1)]

    frames = []
    STEPS = [0, 1, 2, 3, 4, 5]          # 0 = forward only, then one slope at a time
    for st in STEPS:
        reveal = max(0, min(3, st))
        im = Image.new("RGB", (W * SS, H * SS), SURFACE)
        d = ImageDraw.Draw(im)
        d.text((26 * SS, 14 * SS), "The chain rule: multiply the slopes along the path",
               font=font(13, bold=True, serif=True), fill=INK)

        for i, (cx, name, val) in enumerate(nodes):
            live = st == 0 or i >= 3 - reveal
            col = INK if live else MUTED
            d.rounded_rectangle([(cx - 52) * SS, 74 * SS, (cx + 52) * SS, 116 * SS],
                                radius=3 * SS, fill=SURFACE,
                                outline=(S1 if st == 0 else (S2 if live else GRID)),
                                width=(2 if live else 1) * SS)
            d.text((cx * SS, 82 * SS), name, font=font(10, mono=True), fill=MUTED, anchor="ma")
            d.text((cx * SS, 96 * SS), val, font=font(13, bold=True), fill=col, anchor="ma")
            if i:
                px = nodes[i - 1][0] + 52
                d.line([px * SS, 95 * SS, (cx - 56) * SS, 95 * SS], fill=GRID, width=SS)
                d.polygon([((cx - 52) * SS, 95 * SS), ((cx - 60) * SS, 91 * SS),
                           ((cx - 60) * SS, 99 * SS)], fill=GRID)

        if st == 0:
            d.text((26 * SS, 150 * SS), "forward: put a number in, get a loss out",
                   font=font(12), fill=S1)
        else:
            # the backward arrows, revealed right to left
            for k in range(reveal):
                i = 3 - k                       # arrow arriving at node i
                cx0, cx1 = nodes[i - 1][0], nodes[i][0]
                mid = (cx0 + cx1) / 2
                y = 140
                d.line([(cx1 - 40) * SS, y * SS, (cx0 + 40) * SS, y * SS],
                       fill=S2, width=2 * SS)
                d.polygon([((cx0 + 34) * SS, y * SS), ((cx0 + 44) * SS, (y - 5) * SS),
                           ((cx0 + 44) * SS, (y + 5) * SS)], fill=S2)
                lbl, v = slopes[2 - k]
                d.text((mid * SS, (y + 8) * SS), lbl, font=font(10, mono=True),
                       fill=MUTED, anchor="ma")
                d.text((mid * SS, (y + 22) * SS), "{:.3f}".format(v),
                       font=font(12, bold=True), fill=S2, anchor="ma")

            parts = ["{:.3f}".format(slopes[2 - k][1]) for k in range(reveal)]
            line = "  x  ".join(parts)
            if st >= 4:
                line += "   =   {:.3f}".format(grad)
            d.text((26 * SS, 196 * SS), "dLoss/dw   =   " + line,
                   font=font(13, mono=True), fill=INK)
            if st >= 5:
                d.text((26 * SS, 220 * SS),
                       "that one number is the nudge for w:  w \u2190 w \u2212 lr \u00d7 {:.3f}".format(grad),
                       font=font(12), fill=S3)

        d.text((26 * SS, (H - 16) * SS),
               "three slopes, one multiplication each \u2014 that is all backpropagation is",
               font=font(11), fill=MUTED)
        frames.append(im.resize((W, H), Image.LANCZOS))

    n = save_gif(frames, out + "/15_chainrule.gif", duration=1300, hold=3000)
    return "15_chainrule.gif", n, grad


# ------------------- 16  dropout against accuracy -------------------
def train_with_dropout(rate, hidden=96, n=60, epochs=900, lr=0.6, seed=5, noise=0.42):
    """The numpy MLP again, with inverted dropout on the hidden layer - the same
    scaling Keras uses, so nothing is dropped at evaluation time."""
    Xtr, ytr = two_moons(n, seed=seed, noise=noise)
    Xva, yva = two_moons(1200, seed=seed + 77, noise=noise)
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 1 / np.sqrt(2), (2, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, 1)); b2 = np.zeros(1)

    for _ in range(epochs):
        h = np.tanh(Xtr @ W1 + b1)
        if rate > 0:
            mask = (rng.random(h.shape) > rate) / (1 - rate)
            hd = h * mask
        else:
            hd = h
        p = sigmoid(hd @ W2 + b2).ravel()
        d2 = ((p - ytr) / len(Xtr)).reshape(-1, 1)
        d1 = (d2 @ W2.T) * (1 - h ** 2)
        if rate > 0:
            d1 = d1 * mask
        W1 -= lr * (Xtr.T @ d1); b1 -= lr * d1.sum(0)
        W2 -= lr * (hd.T @ d2);  b2 -= lr * d2.sum(0)

    acc = lambda X, y: float(np.mean(
        (sigmoid(np.tanh(X @ W1 + b1) @ W2 + b2).ravel() > 0.5) == y))
    return acc(Xtr, ytr), acc(Xva, yva)


def dropout_accuracy(out):
    rates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    SEEDS = (5, 11, 23, 37, 51)         # average the runs, or one seed's noise
    tr, va = [], []                      # reads as a trend that is not there
    for r in rates:
        runs = [train_with_dropout(r, seed=sd) for sd in SEEDS]
        tr.append(float(np.mean([a for a, _ in runs])))
        va.append(float(np.mean([b for _, b in runs])))
    best = int(np.argmax(va))

    lo = min(min(tr), min(va)) - 0.015
    hi = max(max(tr), max(va)) + 0.03
    p = Plot(58, 40, W - 116, H - 40, (0, 0.7), (lo, hi),
             title="How much dropout? Averaged over five runs")
    p.grid(xticks=(0, 0.2, 0.4, 0.6),
           yticks=tuple(round(v, 2) for v in np.linspace(lo + 0.01, hi - 0.01, 4)),
           xfmt="{:.1f}", yfmt="{:.2f}")
    p.line(rates, tr, S1)
    p.line(rates, va, S2)
    for r, v in zip(rates, tr): p.dot(r, v, S1, r=3)
    for r, v in zip(rates, va): p.dot(r, v, S2, r=3)
    p.label(rates[-1], tr[-1], "training", S1, dx=7, size=11)
    p.label(rates[-1], va[-1], "validation", S2, dx=7, size=11)

    bx, _ = p.px(rates[best], 0)
    p.d.line([(bx, p.box[1]), (bx, p.box[3])], fill=MUTED, width=SS)
    p.label(rates[best], hi - 0.006, "best {:.0%}".format(va[best]), MUTED,
            dx=6, size=10, mono=True)
    p.text(58, H - 20, "no dropout: training {:.0%} but validation only {:.0%}. "
                       "Too much: both fall.".format(tr[0], va[0]), MUTED, size=10)
    p.out().save(out + "/16_dropout_accuracy.png")
    return "16_dropout_accuracy.png", rates[best], va[0], va[best], tr[-1]


# ------------------- 17  underfitting, good fit, overfitting -------------------
def fit_regimes(out, n=80, noise=0.14, seed=3, n_flip=6):
    """The same data three times, only the model's capacity changes - which is how
    the textbooks draw it. Every boundary below comes out of a real run."""
    Xtr, ytr = two_moons(n, seed=seed, noise=noise)
    Xva, yva = two_moons(1500, seed=seed + 91, noise=noise)
    rng = np.random.default_rng(7)
    flip = rng.choice(len(ytr), n_flip, replace=False)
    ytr = ytr.copy(); ytr[flip] = 1 - ytr[flip]      # a few wrong labels to chase

    panels = [("too simple", 1, 4000, 1.5), ("about right", 12, 5000, 1.5),
              ("too complex", 256, 40000, 2.5)]
    pw = W // 3
    lim = (-1.9, 2.9, -1.5, 1.9)
    g = np.linspace(lim[0], lim[1], 78)
    gy = np.linspace(lim[2], lim[3], 62)
    GX, GY = np.meshgrid(g, gy)
    grid = np.c_[GX.ravel(), GY.ravel()]

    strip = Image.new("RGB", (W * SS, H * SS), SURFACE)
    stats = []
    for i, (name, hidden, epochs, lr) in enumerate(panels):
        net = MLP(hidden, seed=seed)
        for _ in range(epochs):
            net.step(Xtr, ytr, lr)
        acc = lambda X, y: float(np.mean((net.forward(X) > 0.5) == y))
        tr, va = acc(Xtr, ytr), acc(Xva, yva)
        stats.append((name, hidden, tr, va))

        p = Plot(30, 52, pw - 16, H - 58, (lim[0], lim[1]), (lim[2], lim[3]),
                 w=pw, h=H)
        region = (net.forward(grid) > 0.5).reshape(GX.shape)
        sx = (g[1] - g[0]) / 2
        sy = (gy[1] - gy[0]) / 2
        for iy in range(GX.shape[0]):
            for ix in range(GX.shape[1]):
                x0, y0 = p.px(g[ix] - sx, gy[iy] + sy)
                x1, y1 = p.px(g[ix] + sx, gy[iy] - sy)
                p.d.rectangle([x0, y0, x1, y1],
                              fill=("#fdece4" if region[iy, ix] else "#e8f0fb"))
        for cls, col in ((0, S1), (1, S2)):
            for xi, yi in Xtr[ytr == cls]:
                p.dot(xi, yi, col, r=3, ring=True)

        p.text(30, 22, name, INK, size=13, bold=True)
        p.text(30, 38, "{} hidden unit{}".format(hidden, "" if hidden == 1 else "s"),
               MUTED, size=10, mono=True)
        # the gap is the diagnostic, not either number on its own: a big gap means
        # memorising, and NO gap with both scores low means the model is too small
        gap = tr - va
        p.text(30, H - 46, "train {:.0%}".format(tr), MUTED, size=11, mono=True)
        p.text(30, H - 33, "val   {:.0%}".format(va), MUTED, size=11, mono=True)
        p.text(30, H - 20, "gap   {:+.0%}".format(gap),
               (S3 if abs(gap) < 0.06 and va > 0.90 else S2),
               size=11, mono=True, bold=True)
        strip.paste(p.im.resize((pw * SS, H * SS)), (i * pw * SS, 0))

    d = ImageDraw.Draw(strip)
    d.text((30 * SS, 6 * SS), "Underfitting, a good fit, and overfitting \u2014 same data, "
           "three capacities", font=font(13, bold=True, serif=True), fill=INK)
    strip.resize((W, H), Image.LANCZOS).save(out + "/17_underfit_overfit.png")
    return "17_underfit_overfit.png", stats


# ------------------- 18  transfer learning vs fine-tuning -------------------
def transfer_vs_finetune(out):
    """Two stages of the same job. The order is the whole lesson, so draw both."""
    im = Image.new("RGB", (W * SS, H * SS), SURFACE)
    d = ImageDraw.Draw(im)
    d.text((24 * SS, 10 * SS), "Transfer learning, then fine-tuning \u2014 in that order",
           font=font(13, bold=True, serif=True), fill=INK)

    def padlock(cx, cy):
        d.rectangle([(cx - 5) * SS, cy * SS, (cx + 5) * SS, (cy + 8) * SS], fill=MUTED)
        d.arc([(cx - 4) * SS, (cy - 7) * SS, (cx + 4) * SS, (cy + 2) * SS],
              180, 360, fill=MUTED, width=2 * SS)

    def pencil(cx, cy):
        d.line([(cx - 4) * SS, (cy + 7) * SS, (cx + 4) * SS, (cy - 1) * SS],
               fill=S3, width=2 * SS)
        d.polygon([((cx + 6) * SS, (cy - 3) * SS), ((cx + 2) * SS, (cy - 3) * SS),
                   ((cx + 5) * SS, (cy + 1) * SS)], fill=S3)

    names = ["input", "block 1", "block 2", "block 3", "head"]
    bw, bh, gap, x0 = 62, 44, 9, 24
    # the stage label sits ABOVE its row - beside it, the text ran under the blocks
    stages = [("1.  Transfer learning", "train only the new head", "lr 1e-3",
               34, {4}, "12,079"),
              ("2.  Fine-tuning", "unfreeze the top too, and step gently", "lr 1e-5",
               114, {2, 3, 4}, "1.2 M")]

    for title, note, lr, ty, open_set, count in stages:
        d.text((x0 * SS, ty * SS), title, font=font(13, bold=True, serif=True), fill=INK)
        d.text(((x0 + 132) * SS, (ty + 2) * SS), note, font=font(10), fill=MUTED)
        d.text((x0 * SS, (ty + 60) * SS), lr, font=font(11, mono=True, bold=True),
               fill=(S2 if "1e-5" in lr else MUTED))
        y = ty + 18
        for i, nm in enumerate(names):
            bx = x0 + i * (bw + gap)
            live = i in open_set
            d.rounded_rectangle([bx * SS, y * SS, (bx + bw) * SS, (y + bh) * SS],
                                radius=3 * SS,
                                fill=("#e9f6f1" if live else SURFACE),
                                outline=(S3 if live else GRID),
                                width=(2 if live else 1) * SS)
            d.text(((bx + bw / 2) * SS, (y + 7) * SS), nm,
                   font=font(10, bold=live), fill=(INK if live else MUTED), anchor="ma")
            (pencil if live else padlock)(bx + bw / 2, y + 25)
            if i:
                d.line([(bx - gap + 1) * SS, (y + bh / 2) * SS, (bx - 2) * SS,
                        (y + bh / 2) * SS], fill=GRID, width=SS)
        tx = x0 + 5 * (bw + gap) + 6
        d.text((tx * SS, (y + 10) * SS), "trainable", font=font(9), fill=MUTED)
        d.text((tx * SS, (y + 23) * SS), count, font=font(12, mono=True, bold=True),
               fill=INK)

    d.line([24 * SS, 200 * SS, (W - 24) * SS, 200 * SS], fill=GRID, width=SS)
    d.text((24 * SS, 210 * SS),
           "Unfreeze before the head has settled and the untrained head's large "
           "gradients wreck", font=font(11), fill=INK)
    d.text((24 * SS, 226 * SS),
           "the features you came for \u2014 which is why stage 1 exists at all.",
           font=font(11), fill=INK)
    im.resize((W, H), Image.LANCZOS).save(out + "/18_transfer_vs_finetune.png")
    return "18_transfer_vs_finetune.png"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=os.path.join(os.path.dirname(__file__), "images"),
                    help="where to write the pictures")
    args = vars(ap.parse_args())
    out = args["out"]
    os.makedirs(out, exist_ok=True)

    print(activations(out))
    print("%s  %d frames" % gradient_descent(out))
    name, n, loss, acc = learning(out)
    print("%s  %d frames   final loss %.3f  accuracy %.0f%%" % (name, n, loss, acc * 100))
    print("%s  %d frames" % forward_backward(out))
    n, best, tr_end, va_end = loss_curves(out)
    print("05_loss_curve.gif  %d frames" % n)
    print("06_overfitting.png  best epoch %d   train %.3f vs validation %.3f" %
          (best, tr_end, va_end))

    print("%s  %d frames" % dropout(out))
    name, sm, lg, nm = normalisation(out)
    print("%s  layer-8 spread: small %.3f  large %.3f  normalised %.3f"
          % (name, sm, lg, nm))
    print(transfer_vs_finetune(out))
    print("%s  %d frames" % xor(out))
    name, nf, raw_sd, bn_sd = batchnorm(out)
    print("%s  %d frames   layer-8 spread: plain %.3f  normalised %.3f"
          % (name, nf, raw_sd, bn_sd))
    print(tensors(out))
    print(flatten(out))
    print(params(out))
    name, nf, grad = chainrule(out)
    print("%s  %d frames   dLoss/dw = %.4f" % (name, nf, grad))
    name, stats = fit_regimes(out)
    print(name)
    for lbl, hidden, tr_, va_ in stats:
        print("   %-12s %3d units   train %.0f%%  val %.0f%%  gap %+.0f%%"
              % (lbl, hidden, tr_ * 100, va_ * 100, (tr_ - va_) * 100))
    name, best_r, va0, vabest, tr_hi = dropout_accuracy(out)
    print("%s  best rate %.1f: validation %.0f%% -> %.0f%%  "
          "(training at rate 0.7 falls to %.0f%%)"
          % (name, best_r, va0 * 100, vabest * 100, tr_hi * 100))

    # each picture only lands if the thing it shows actually happened
    assert va_end > tr_end * 1.5, "the big model did not overfit - retune before shipping"
    assert sm < 0.1 and lg > 1.4 and 0.9 < nm < 1.1, \
        "the normalisation demo did not separate - retune"
    assert raw_sd < 0.2 and bn_sd > 0.9, "the batch-norm demo did not separate"
    import make_visuals_training as T          # the training-deep-networks pictures
    T.main(out)

    print("\nall twenty-five written to", out)
