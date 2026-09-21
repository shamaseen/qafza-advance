"""Chapter 5 slides:  python3 build.py   (needs OpenCV, NumPy, Pillow)

Draws the figures with ../make_figures.py, adds the step-by-step animations made here,
and writes the deck with the shared shell from ../../slides_kit. skip.jpg and seg.jpg are
kept as they were drawn for the earlier chapter guide.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C5 = os.path.dirname(HERE)
CV = os.path.dirname(C5)
sys.path.insert(0, os.path.join(CV, "slides_kit"))
sys.path.insert(0, C5)

import math
import numpy as np
import cv2
import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, WHITE, MARK, FLAG, GREEN
import deck
import make_figures as MF

OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)
W = 960
MF.main(OUT)


def load(*parts):
    img = cv2.imread(os.path.join(CV, *parts))
    assert img is not None, parts
    return img


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def frame(title, h=440):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    return f


coins = load("Chapter 4", "coins.jpg")
elon = load("Chapter 3", "session 2", "images", "elon.jpg")

# ---------------------------------------------------------------- kernels.png
eg = cv2.cvtColor(elon, cv2.COLOR_BGR2GRAY)
KERNELS = [("edge", np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], float), 0, ["-1"] * 4 + ["8"] + ["-1"] * 4),
           ("sharpen", np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float), 0, None),
           ("emboss", np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], float), 128, None),
           ("blur", np.full((3, 3), 1 / 9), 0, ["1/9"] * 9)]
f = frame("A filter is chapter 4's kernel -- in a CNN, the numbers are learned", 400)
for k, (name, K, delta, labels) in enumerate(KERNELS):
    x = 24 + k * 232
    f.image(cv2.filter2D(eg, -1, K, delta=delta), x, 64, 180, 180)
    f.text(x + 90, 262, name + (" (+128 so negatives show)" if delta else ""), 13, "monob", INK, anchor="ma")
    txt = labels or [("%g" % v) for v in K.ravel()]
    f.grid(K, x + 39, 282, 34, lambda r, c, v: WHITE, lambda r, c, v, t=txt: (t[r * 3 + c], INK), px=12)
f.im.save(os.path.join(OUT, "kernels.png"), optimize=True)

# ----------------------------------------------------------- pool_shrink.png
def maxpool(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).max(axis=(1, 3))


p112 = cv2.resize(eg, (112, 112), interpolation=cv2.INTER_AREA)
steps = [p112, maxpool(p112)]
steps += [maxpool(steps[-1]), maxpool(maxpool(steps[-1]))]
f = frame("Pool three times: 112 -> 56 -> 28 -> 14, and it is still a face", 300)
for k, im in enumerate(steps):
    x = 24 + k * 232
    f.image(im, x, 64, 190, 190, nearest=True)
    f.text(x + 95, 272, "%d x %d" % im.shape + ("" if k == 0 else "  (MaxPooling2D)"), 13, "monob", INK, anchor="ma")
f.im.save(os.path.join(OUT, "pool_shrink.png"), optimize=True)

# ------------------------------------------------------------------- conv.gif
g = cv2.cvtColor(coins, cv2.COLOR_BGR2GRAY)
score = cv2.boxFilter(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)), -1, (7, 7))
score[:12], score[-12:], score[:, :12], score[:, -12:] = 0, 0, 0, 0
cy, cx = np.unravel_index(int(score.argmax()), score.shape)
P = g[cy - 3:cy + 4, cx - 3:cx + 4].astype(int)
K = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
BIAS = 10
sums = np.array([[(P[r:r + 3, c:c + 3] * K).sum() for c in range(5)] for r in range(5)])
ref = cv2.filter2D(P.astype(np.float32), -1, K.astype(np.float32), borderType=cv2.BORDER_CONSTANT)[1:-1, 1:-1]
assert np.allclose(sums, ref)
fmap = np.maximum(0, sums + BIAS)
top = max(np.abs(sums).max(), 1)
frames = []
stops = [(r, c) for r in range(5) for c in range(5)]
for k in range(len(stops) + 8):
    r, c = stops[min(k, 24)]
    f = frame("One stop of a convolution: multiply, add, bias, ReLU")
    f.text(24, 74, "input (real pixels)", 13.5, "serif", QUIET)
    f.grid(P, 24, 100, 40, lambda rr, cc, v: D.gray_fill(v), lambda rr, cc, v: (str(int(v)), D.on_gray(v)), px=12, line=(150, 160, 166))
    f.rect(24 + c * 40, 100 + r * 40, 24 + (c + 3) * 40, 100 + (r + 3) * 40, outline=FLAG, w=3)
    f.text(336, 74, "weights", 13.5, "serif", QUIET)
    f.grid(K, 336, 100, 30, lambda rr, cc, v: blend(WHITE, FLAG, .5) if v > 0 else (blend(WHITE, MARK, .5) if v < 0 else WHITE),
           lambda rr, cc, v: (str(int(v)), INK), px=12)
    prod = P[r:r + 3, c:c + 3] * K
    f.text(446, 74, "input x weights", 13.5, "serif", QUIET)
    f.grid(prod, 446, 100, 40, lambda rr, cc, v: WHITE, lambda rr, cc, v: (str(int(v)), INK), px=11)
    s = int(sums[r, c])
    f.text(336, 246, "add them:    %d" % s, 15, "mono", INK)
    f.text(336, 272, "+ bias:      %d" % (s + BIAS), 15, "mono", INK)
    f.text(336, 298, "ReLU:        %d" % fmap[r, c], 15, "monob", FLAG if fmap[r, c] else QUIET)
    f.text(336, 330, "ReLU keeps positives,", 14, "serif", QUIET)
    f.text(336, 350, "turns negatives into 0", 14, "serif", QUIET)
    f.text(640, 74, "feature map", 13.5, "serif", QUIET)
    done = np.full((5, 5), -1)
    for rr, cc in stops[:min(k, 24) + 1]:
        done[rr, cc] = fmap[rr, cc]
    f.grid(done, 640, 100, 52, lambda rr, cc, v: FAINT if v < 0 else blend(WHITE, MARK, v / max(fmap.max(), 1)),
           lambda rr, cc, v: None if v < 0 else (str(int(v)), INK), px=13, line=(170, 180, 186))
    f.rect(640 + c * 52, 100 + r * 52, 640 + (c + 1) * 52, 100 + (r + 1) * 52, outline=FLAG, w=2.5)
    f.text(24, 410, "These nine weights find a dark-above, bright-below edge. In a CNN nobody writes them: training picks them.", 14.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "conv.gif"), ms=320)

# ------------------------------------------------------------- stride_pad.gif
PANELS = [("strides=1, padding=\"valid\"", 1, 0), ("strides=2, padding=\"valid\"", 2, 0), ("strides=1, padding=\"same\"", 1, 1)]
CELL, OCELL = 20, 16
frames = []
F = 25
for fi in range(F + 8):
    prog = min(fi, F - 1) / (F - 1)
    f = frame("strides and padding: how many stops the window makes", 440)
    for k, (label, s, pad) in enumerate(PANELS):
        N = 7 + 2 * pad
        pos = list(range(0, N - 3 + 1, s))
        n_out = len(pos)
        stops_ = [(a, b) for a in pos for b in pos]
        idx = int(round(prog * (len(stops_) - 1)))
        x0 = 24 + k * 312 + (280 - N * CELL) / 2
        f.text(24 + k * 312, 64, label, 12.5, "monob", INK)
        for r in range(N):
            for c in range(N):
                is_pad = pad and (r in (0, N - 1) or c in (0, N - 1))
                f.rect(x0 + c * CELL, 84 + r * CELL, x0 + (c + 1) * CELL, 84 + (r + 1) * CELL,
                       fill=(236, 240, 242) if is_pad else WHITE, outline=RULE, w=0.6)
                if is_pad:
                    f.text(x0 + (c + .5) * CELL, 84 + (r + .5) * CELL, "0", 9, "mono", QUIET, anchor="mm")
        a, b = stops_[idx]
        f.rect(x0 + b * CELL, 84 + a * CELL, x0 + (b + 3) * CELL, 84 + (a + 3) * CELL, outline=FLAG, w=2.5)
        ox = 24 + k * 312 + (280 - n_out * OCELL) / 2
        f.text(24 + k * 312, 284, "output: %d x %d" % (n_out, n_out), 13, "monob", MARK)
        for j, (aa, bb) in enumerate(stops_):
            rr, cc = pos.index(aa), pos.index(bb)
            f.rect(ox + cc * OCELL, 300 + rr * OCELL, ox + (cc + 1) * OCELL, 300 + (rr + 1) * OCELL,
                   fill=blend(WHITE, MARK, .55) if j <= idx else WHITE, outline=RULE, w=0.6)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "stride_pad.gif"), ms=190)

# ------------------------------------------------------------------- pool.gif
rng = np.random.default_rng(4)
X = rng.integers(0, 10, (6, 6))
out = X.reshape(3, 2, 3, 2).max(axis=(1, 3))
frames = []
pstops = [(r, c) for r in range(3) for c in range(3)]
for k in range(len(pstops) + 6):
    r, c = pstops[min(k, 8)]
    blk = X[2 * r:2 * r + 2, 2 * c:2 * c + 2]
    f = frame("Max pooling: keep the biggest number in every 2 x 2 block", 420)
    f.grid(X, 24, 80, 50, lambda rr, cc, v: blend(WHITE, MARK, v / 12), lambda rr, cc, v: (str(int(v)), INK), px=16)
    f.rect(24 + 2 * c * 50, 80 + 2 * r * 50, 24 + (2 * c + 2) * 50, 80 + (2 * r + 2) * 50, outline=FLAG, w=3)
    f.text(360, 110, "the block:  %s" % "  ".join(str(int(v)) for v in blk.ravel()), 16, "mono", INK)
    f.text(360, 146, "max = %d" % blk.max(), 22, "monob", FLAG)
    f.text(360, 180, "(an average would give %.2f)" % blk.mean(), 14, "serif", QUIET)
    done = np.full((3, 3), -1)
    for rr, cc in pstops[:min(k, 8) + 1]:
        done[rr, cc] = out[rr, cc]
    f.grid(done, 700, 110, 64, lambda rr, cc, v: FAINT if v < 0 else blend(WHITE, MARK, v / 12),
           lambda rr, cc, v: None if v < 0 else (str(int(v)), INK), px=18, line=(170, 180, 186))
    f.rect(700 + c * 64, 110 + r * 64, 700 + (c + 1) * 64, 110 + (r + 1) * 64, outline=FLAG, w=2.5)
    f.text(700, 84, "6 x 6  ->  3 x 3", 13.5, "monob", INK)
    for n_, line in enumerate(["No weights to learn:", "MaxPooling2D(pool_size=2) just picks,",
                               "so three numbers in every four", "are thrown away."]):
        f.text(360, 250 + n_ * 24, line, 15, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "pool.gif"), ms=650)

# receptive.gif and separable.gif are drawn in wiring_gifs.py, every connection counted

# ---------------------------------------------------------------- fmaps.gif
cg = MF.coins()


def oriented(theta, n):
    k = np.zeros((n, n))
    c, band = (n - 1) / 2, max(1.0, n / 10)
    for r in range(n):
        for col in range(n):
            d = -(col - c) * math.sin(theta) + (r - c) * math.cos(theta)
            if abs(d) < band:
                k[r, col] = 2.0
            elif abs(d) < 3 * band:
                k[r, col] = -1.0
    return k - k.sum() / k.size


BANK = [(oriented(math.radians(a), n), n, a) for n in (5, 13) for a in (0, 45, 90, 135)]
maps = [MF.stretch(np.abs(MF.conv2d(cg, k))) for k, _, _ in BANK]
MH = 290 * cg.shape[0] / cg.shape[1]
frames = []
for i, (k, n, a) in enumerate(BANK):
    f = frame("A layer holds many filters: one feature map each", 440)
    f.image(cg, 24, 74, 290, MH)
    f.text(169, 74 + MH + 16, "input", 13.5, "serif", QUIET, anchor="ma")
    lo, hi = k.min(), k.max()
    f.grid(k, 340, 90, 130 / n, lambda r, c, v: D.gray_fill(24 + (v - lo) / (hi - lo) * 226))
    f.text(405, 234, "filter %d of 8" % (i + 1), 13.5, "monob", INK, anchor="ma")
    f.image(maps[i], 496, 74, 290, MH)
    f.text(641, 74 + MH + 16, "its feature map", 13.5, "serif", QUIET, anchor="ma")
    f.text(800, 100, "a %d x %d line" % (n, n), 15, "bold", INK)
    f.text(800, 126, "detector,", 15, "serif", INK)
    f.text(800, 150, "at %d degrees" % a, 15, "serif", INK)
    for j in range(8):
        x = 24 + j * 114
        if j <= i:
            f.image(maps[j], x, 330, 104, 104 * cg.shape[0] / cg.shape[1], border=FLAG if j == i else RULE)
        else:
            f.rect(x, 330, x + 104, 330 + 104 * cg.shape[0] / cg.shape[1], fill=FAINT, outline=RULE)
    frames.append(f)
frames += [frames[-1]] * 2
D.save_gif(frames, os.path.join(OUT, "fmaps.gif"), ms=1400)

# ----------------------------------------------------------------------- deck
SPEC_STYLE = "<style>.spec td{padding:3px 14px 3px 0!important;font-size:15px;line-height:1.25!important}.spec th{font-size:14px}</style>"


def spec(part, heading, rows_, after, style=False):
    head = "<tr><th>layer</th><th>type</th><th>maps</th><th>size</th><th>kernel</th><th>stride</th></tr>"
    body = "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % v for v in row) for row in rows_)
    return ('<section class="slide" data-part="%d">%s\n  <h2>%s</h2>\n  <table class="t spec">%s%s</table>\n'
            '  <p style="margin-top:12px;font-size:17px">%s</p>\n</section>' % (part, SPEC_STYLE if style else "", heading, head, body, after))


X_ = "&times;"
LENET = [("Out", "fully connected", "&ndash;", "10", "&ndash;", "&ndash;"), ("F6", "fully connected", "&ndash;", "84", "&ndash;", "&ndash;"),
         ("C5", "convolution", "120", "1" + X_ + "1", "5" + X_ + "5", "1"), ("S4", "avg pooling", "16", "5" + X_ + "5", "2" + X_ + "2", "2"),
         ("C3", "convolution", "16", "10" + X_ + "10", "5" + X_ + "5", "1"), ("S2", "avg pooling", "6", "14" + X_ + "14", "2" + X_ + "2", "2"),
         ("C1", "convolution", "6", "28" + X_ + "28", "5" + X_ + "5", "1"), ("In", "input", "1", "32" + X_ + "32", "&ndash;", "&ndash;")]
ALEX = [("Out", "fully connected", "&ndash;", "1,000", "&ndash;", "&ndash;"), ("F10", "fully connected", "&ndash;", "4,096", "&ndash;", "&ndash;"),
        ("F9", "fully connected", "&ndash;", "4,096", "&ndash;", "&ndash;"), ("S8", "max pooling", "256", "6" + X_ + "6", "3" + X_ + "3", "2"),
        ("C7", "convolution", "256", "13" + X_ + "13", "3" + X_ + "3", "1"),
        ("C6", "convolution", "384", "13" + X_ + "13", "3" + X_ + "3", "1"), ("C5", "convolution", "384", "13" + X_ + "13", "3" + X_ + "3", "1"),
        ("S4", "max pooling", "256", "13" + X_ + "13", "3" + X_ + "3", "2"), ("C3", "convolution", "256", "27" + X_ + "27", "5" + X_ + "5", "1"),
        ("S2", "max pooling", "96", "27" + X_ + "27", "3" + X_ + "3", "2"), ("C1", "convolution", "96", "55" + X_ + "55", "11" + X_ + "11", "4"),
        ("In", "input", "3 (RGB)", "227" + X_ + "227", "&ndash;", "&ndash;")]

# --------------------------------------------- the architectures, drawn from real models
import json as _json
ARCH = _json.load(open(os.path.join(HERE, "arch_models.json")))


def arch_frame(key, raw, title, say, lines, out_name):
    rep = ARCH[key]
    im = cv2.imread(os.path.join(OUT, raw))
    h, w = im.shape[:2]
    scale = min(900.0 / w, 340.0 / h)
    dw, dh = w * scale, h * scale
    rows = lines(rep)
    f = frame(title, int(92 + dh + 18 + 30 + 26 * len(rows) + 16))    # as tall as its content, no more
    f.text(24, 56, say, 15.5, "serif", QUIET)
    f.image(im, (W - dw) / 2, 92, dw, dh)
    y = 92 + dh + 18
    lx = 24                                     # the legend, in arch_models.py's own colours
    for name, (fill, line) in ARCH["palette"].items():
        rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
        f.rect(lx, y + 2, lx + 16, y + 16, fill=rgb(fill), outline=rgb(line), w=1.2)
        f.text(lx + 24, y + 1, name, 13, "mono", INK)
        lx += 40 + 9 * len(name) + 30
    y += 30
    for text_, kind, col in rows:
        f.text(24, y, text_, 15.5 if kind == "serif" else 13, kind, col)
        y += 26
    D.save_png(f, os.path.join(OUT, out_name))


arch_frame("LeNet5", "lenet5_arch_raw.png", "LeNet-5, 1998, drawn from the model itself",
           "Every block is a real Keras layer, sized from the log of its real output shape. The input is a 32 x 32 digit.",
           lambda r: [("Two convolutions and two average pools take 32 x 32 x 1 to 5 x 5 x 16; C5 "
                       "turns that into 120 numbers, and two dense layers vote.", "serif", INK),
                      ("%s weights in all. Keras counted them and the formula agrees." % "{:,}".format(r["params"]),
                       "monob", GREEN)],
           "lenet_arch.png")
arch_frame("AlexNet", "alexnet_arch_raw.png", "AlexNet, 2012, drawn from the model itself",
           "227 x 227 x 3 in, block sizes on a log scale: width and height shrink, depth grows, until S8 flattens them.",
           lambda r: [("%s weights, and %.0f%% of them are in the three dense layers - the convolutions "
                       "do the seeing almost for free." % ("{:,}".format(r["params"]), 100 * r["dense"] / r["params"]),
                       "serif", INK),
                      ("S8 pools 13 x 13 down to 6 x 6: without it F9 would need %s weights, "
                       "not %s."
                       % ("{:,}".format((13 * 13 * 256 + 1) * 4096), "{:,}".format((6 * 6 * 256 + 1) * 4096)),
                       "serif", QUIET),
                      ("every shape asserted against the published architecture; Keras' count = the formula",
                       "monob", GREEN)],
           "alexnet_arch.png")

# --------------------------------------------- the architecture animations
import arch_gifs as AG
import depth_gifs as DG
import wiring_gifs as WG
import sees_gifs as SG
import gradcam_gifs as GG

DG.main(OUT)                    # the three depth figures
WG.main(OUT)                    # layers and connections, drawn and counted
SG.main(OUT)                    # a real VGG16, from vgg_sees.npz
GG.main(OUT)                    # a real ResNet18's Grad-CAM, from gradcam.npz
AG.gif_invariance(OUT)
AG.gif_inception(OUT)
AG.gif_residual(OUT)
SE_PICK = (0, 1, 2, 4, 5, 6)
AG.gif_se(OUT, [maps[i].astype(np.uint8) for i in SE_PICK],
          ["%d deg, %d x %d" % (BANK[i][2], BANK[i][1], BANK[i][1]) for i in SE_PICK])

# ------------------------------------------------------------------- vgg.png
# VGG16, counted rather than quoted: five conv blocks, then the dense head
VGG = [(2, 64, 224), (2, 128, 112), (3, 256, 56), (3, 512, 28), (3, 512, 14)]   # (convs, maps, input size)
conv_params, prev = [], 3
for n_conv, maps, _ in VGG:
    p = 0
    for j in range(n_conv):
        p += (3 * 3 * prev + 1) * maps
        prev = maps
    conv_params.append(p)
dense = [(7 * 7 * 512 + 1) * 4096, (4096 + 1) * 4096, (4096 + 1) * 1000]
total = sum(conv_params) + sum(dense)

f = Frame(W, 566)
f.text(24, 22, "VGGNet, 2014: one window size, stacked deep", 22, "bold")
f.text(24, 56, "Every convolution is 3 x 3, stride 1, padding same. Only the pooling layers change the size.",
       15.5, "serif", QUIET)
BASE = 300
for k, ((n_conv, maps, size), p) in enumerate(zip(VGG, conv_params)):
    x = 24 + k * 152
    h = 40 + 130 * (size / 224) ** 0.5
    f.rect(x, BASE - h, x + 132, BASE, fill=blend(WHITE, MARK, 0.18 + 0.62 * maps / 512), outline=RULE)
    f.text(x + 66, BASE - h - 22, "%d x conv 3 x 3" % n_conv, 13, "monob", INK, anchor="ma")
    f.text(x + 66, BASE - h / 2 - 16, "%d maps" % maps, 15, "bold", INK if maps < 256 else WHITE, anchor="ma")
    f.text(x + 66, BASE - h / 2 + 6, "%d x %d" % (size, size), 12.5, "mono",
           QUIET if maps < 256 else WHITE, anchor="ma")
    f.text(x + 66, BASE + 14, "%.1fM" % (p / 1e6) if p > 1e6 else "%.0fK" % (p / 1e3), 13, "monob", MARK, anchor="ma")
    f.text(x + 66, BASE + 34, "then max pool 2 x 2", 11.5, "mono", QUIET, anchor="ma")
x = 24 + 5 * 152
f.rect(x, BASE - 80, x + 132, BASE, fill=FAINT, outline=RULE)
f.text(x + 66, BASE - 102, "the dense head", 13, "monob", INK, anchor="ma")
f.text(x + 66, BASE - 58, "4096, 4096", 14, "bold", INK, anchor="ma")
f.text(x + 66, BASE - 36, "then 1000", 14, "bold", INK, anchor="ma")
f.text(x + 66, BASE + 14, "%.1fM" % (sum(dense) / 1e6), 13, "monob", FLAG, anchor="ma")

f.line(24, 396, 936, 396)
f.text(24, 416, "Why 3 x 3 twice instead of 5 x 5 once", 17, "bold")
GX, GY, CELL = 24, 448, 20
for r in range(5):
    for c in range(5):
        f.rect(GX + c * CELL, GY + r * CELL, GX + (c + 1) * CELL, GY + (r + 1) * CELL, fill=WHITE, outline=RULE, w=0.6)
f.rect(GX, GY, GX + 3 * CELL, GY + 3 * CELL, outline=MARK, w=2)
f.rect(GX + 2 * CELL, GY + 2 * CELL, GX + 5 * CELL, GY + 5 * CELL, outline=FLAG, w=2)
f.text(GX + 116, GY + 4, "two 3 x 3 windows, one after the other, reach across the same 5 x 5", 15, "serif", INK)
f.text(GX + 116, GY + 28, "2 x (3 x 3) = 18 weights per channel pair, against 5 x 5 = 25: %d%% fewer," % round(100 * (25 - 18) / 25),
       15, "serif", INK)
f.text(GX + 116, GY + 52, "and a ReLU in between, so the pair is not just one bigger linear filter.", 15, "serif", INK)
f.text(GX + 116, GY + 82, "VGG16 comes to %.1fM weights, and %.0f%% of them are in the first dense layer alone."
       % (total / 1e6, 100 * dense[0] / total), 15, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "vgg.png"))
print("VGG16 total %.1fM, first dense %.1fM" % (total / 1e6, dense[0] / 1e6))

# ------------------------------------------------------------- transfer.png
# Graphviz lays out the two training steps; every number comes from transfer.json, which
# transfer.py measured on the notebook's own Xception + Dense(5) model
import shutil
import subprocess
TR = _json.load(open(os.path.join(HERE, "transfer.json")))
assert TR["frozen"] == TR["head"] == (TR["features"] + 1) * TR["classes"]
assert TR["unfrozen"] + TR["bn_stats"] == TR["total"] == TR["base"] + TR["head"]
lr_drop = TR["lr"][0] / TR["lr"][1]
assert 10 <= lr_drop <= 100                     # the rule the text slide states
ROW = """
  subgraph cluster_{k} {{ label=<<b>{title}</b>>; labeljust=l; fontsize=17; fontname="STIX"; color="#d6dde1"; style="rounded";
    i{k} [label="224 x 224 x 3\\nflower photo"];
    b{k} [label=<<b>Xception base</b><br/>{layers} layers, {base} weights<br/>{state}>, {look}];
    p{k} [label="GlobalAveragePooling2D\\n{h} x {w} x {d} -> {d}"];
    h{k} [label=<<b>Dense({classes})</b><br/>{head} weights>, fillcolor="#d6e5f7", color="#2a78d6"];
    n{k} [shape=plaintext, style="", label=<{note}>, fontname="STIX", fontsize=16];
    i{k} -> b{k} -> p{k} -> h{k} -> n{k};
  }}"""
rows = ""
for k, frozen in ((2, False), (1, True)):       # rankdir=LR stacks the first cluster lowest
    h, w, d = TR["base_out"]
    rows += ROW.format(
        k=k, h=h, w=w, d=d, layers=TR["layers"], classes=TR["classes"],
        base="{:,}".format(TR["base"]), head="{:,}".format(TR["head"]),
        title="step 1: freeze the base, train the head" if frozen else "step 2: unfreeze, lower the rate",
        state='<font color="#5a6b76">frozen: trainable = False</font>' if frozen
        else '<font color="#2a78d6">trainable = True</font>',
        look='fillcolor="#eceff2", color="#b6c0c6", style="rounded,filled,dashed"' if frozen
        else 'fillcolor="#d6e5f7", color="#2a78d6"',
        note="trains <b>%s</b> weights<br/>(%.2f%%) at lr %g" % ("{:,}".format(TR["frozen"]), 100 * TR["frozen"] / TR["total"], TR["lr"][0])
        if frozen else "trains <b>%s</b><br/>at lr %g: %g x lower" % ("{:,}".format(TR["unfrozen"]), TR["lr"][1], lr_drop))
dot = ('digraph T {\n  graph [rankdir=LR, newrank=true, bgcolor="#f7f8f9", nodesep=0.25, ranksep=0.35, pad=0.1];\n'
       '  node [shape=box, style="rounded,filled", fontname="DejaVu Sans Mono", fontsize=13, color="#d6dde1", '
       'fillcolor="#ffffff", fontcolor="#16242e", margin="0.14,0.08", penwidth=1.4];\n'
       '  edge [color="#5a6b76", arrowsize=0.7, penwidth=1.2];' + rows + "\n}\n")
raw = os.path.join(OUT, "transfer_raw.png")
if shutil.which("dot"):                         # without Graphviz, keep the committed render
    subprocess.run(["dot", "-Tpng", "-Gdpi=170", "-o", raw], input=dot.encode(), check=True)
g = cv2.imread(raw)
gw = 912
gh = gw * g.shape[0] / g.shape[1]
f = Frame(960, int(96 + gh + 136))
f.text(24, 22, "Transfer learning: what each step trains", 22, "bold")
f.text(24, 56, "The chapter notebook's model: a trained Xception base, and a new Dense(%d) head for %d kinds of flower."
       % (TR["classes"], TR["classes"]), 15.5, "serif", QUIET)
f.image(g, 24, 96, gw, gh)
y = 96 + gh + 18
f.text(24, y, "Step 1 trains only the head: (%s inputs + 1 bias) x %d = %s weights. The base keeps what ImageNet taught it."
       % ("{:,}".format(TR["features"]), TR["classes"], "{:,}".format(TR["head"])), 15.5, "serif", INK)
f.text(24, y + 24, "Step 2 lets the base move too, at a rate %g times lower, so the head's large early gradients cannot wreck it."
       % lr_drop, 15.5, "serif", INK)
f.text(24, y + 48, "%s numbers are never trained in either step: batch normalisation's running means and variances."
       % "{:,}".format(TR["bn_stats"]), 15.5, "serif", QUIET)
f.text(24, y + 80, "counted by Keras on the real model, frozen and unfrozen; laid out by Graphviz", 12.5, "monob", GREEN)
D.save_png(f, os.path.join(OUT, "transfer.png"))
print("transfer: step 1 trains %s, step 2 %s, lr %gx lower" % (TR["frozen"], TR["unfrozen"], lr_drop))

slides = [
    deck.title("Qafza advanced course, Computer Vision chapter 5", "Deep Computer Vision with CNNs",
               "Filters that learn, pooling, the architectures that won ImageNet, and what comes after classification."),
    deck.toc("Five parts", [(1, "Why CNNs.", "A dense layer cannot afford a photo."),
                            (2, "Convolution.", "Windows, weights, strides, padding, feature maps."),
                            (3, "Pooling.", "Throwing detail away on purpose."),
                            (4, "The architectures.", "LeNet to SENet."),
                            (5, "Beyond classification.", "Segmentation, and borrowing a trained model.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.table(1, "A dense layer cannot afford a photograph", ("layer", "weights to learn"),
               [("Dense(1000) on 100 &times; 100", "<b>10,001,000</b> &mdash; 10,000 inputs times 1,000 units, plus 1,000 biases"),
                ("Dense(64) on 224 &times; 224", "<b>3,211,328</b>"),
                ("Dense(64) on 28 &times; 28", "<b>50,240</b>"),
                ("Conv2D(64, 7) on any size", "<b>3,200</b> &mdash; the same 7 &times; 7 window reused at every position")],
               "And a dense layer learns <b>this pixel</b>, not <b>this pattern</b>: an eye in one corner teaches it nothing about an eye in the middle."),
    deck.pic(1, "rf_image.gif", "The same idea on a real photograph: after seven layers one number depends on a 24 &times; 24 patch, and on nothing outside it."),
    deck.pic(1, "receptive.gif", "Every wire drawn: a dense layer needs 49, a convolution 15 &mdash; and only 3 distinct weights. Stack three and one unit sees 3, then 5, then 7 pixels."),
    deck.pic(2, "kernels.png", "A convolution filter is chapter 4's kernel. The difference: a CNN is not told these nine numbers &mdash; it <b>learns</b> them."),
    deck.pic(2, "conv.gif", "At every stop the window multiplies, adds, adds a bias and applies ReLU. Each stop fills one cell of the <b>feature map</b>."),
    deck.table(2, "What Conv2D asks you for", ("argument", "what it decides"),
               [("filters", "how many feature maps come out: <b>32</b>, <b>64</b>, <b>128</b> are usual"),
                ("kernel_size", "the window: <code>3</code> means <b>3 &times; 3</b>"),
                ("strides", "how far the window jumps; <b>1</b> by default, <b>2</b> halves the output"),
                ("padding", "<b>\"valid\"</b> (default) shrinks the output; <b>\"same\"</b> pads with zeros and keeps the size"),
                ("activation", "applied to every number that comes out &mdash; usually <code>\"relu\"</code>")],
               "Output size: <code>ceil((in &minus; kernel + 1) / strides)</code> with \"valid\", <code>ceil(in / strides)</code> with \"same\"."),
    deck.pic(2, "stride_pad.gif", "<b>strides</b> sets how far the window jumps; <b>padding=\"same\"</b> adds a ring of zeros so the edge pixels get a full turn."),
    deck.pic(2, "padding.png", "With a 6-wide window jumping 5, <code>\"valid\"</code> never looks at the last 2 pixels; <code>\"same\"</code> pads so every pixel counts."),
    deck.pic(2, "fmap.jpg", "A filter's weights are a small picture; its output is a map of <b>where that picture was found</b>."),
    deck.vid(2, "conv3d.mp4", "The same window in three dimensions, rendered by manim and turned: three channel planes, one 3 &times; 3 &times; 3 window, one number out.", poster="conv3d_poster.png"),
    deck.pic(2, "conv_depth.gif", "The part a single channel hides: a 3 &times; 3 filter is 3 &times; 3 &times; <b>depth</b>, and it adds all three channels into one number."),
    deck.pic(2, "fmaps.gif", "A layer holds dozens of filters. Each makes one feature map, and the stack of maps is the layer's <b>depth</b>."),
    deck.table(2, "Cheap in weights, expensive in memory", ("Conv2D(200, 5, padding=\"same\") on 150 &times; 100 RGB", "how much"),
               [("weights", "(5 &times; 5 &times; 3 + 1) &times; 200 = <b>15,200</b>"),
                ("multiplications", "200 &times; 150 &times; 100 &times; 75 = <b>225 million</b> for one image"),
                ("the output it holds", "200 &times; 150 &times; 100 &times; 4 bytes = <b>12 MB</b>"),
                ("a batch of 100", "<b>1.2 GB</b>, for this one layer")],
               "Training keeps every layer's output for the backward pass. Out of memory? Cut the <b>batch size</b> first."),
    deck.pic(3, "pool.gif", "Max pooling keeps the biggest number in each 2 &times; 2 block. There is nothing to learn &mdash; and the picture halves."),
    deck.pic(3, "invar_shift.gif", "Slide the digit and the picture changes everywhere; after two poolings almost nothing changes. That is the translation invariance pooling buys you."),
    deck.pic(3, "pool_shrink.png", "Halve it three times and the face is still a face: fewer numbers to carry, and less room to overfit."),
    deck.table(3, "What MaxPooling2D asks you for", ("argument", "what it decides"),
               [("pool_size=2", "the block to take the maximum of: 2 &times; 2"),
                ("strides", "defaults to pool_size, so blocks do not overlap and the picture halves"),
                ("padding", "\"valid\" by default: an odd leftover row or column is dropped"),
                ("GlobalAveragePooling2D", "one number per feature map &mdash; what modern networks use instead of Flatten")]),
    deck.pic(3, "invar.png", "Move a shape one pixel and max pooling gives exactly the same answer. Move it a whole block, and the answer moves one cell."),
    deck.pic(3, "equi.jpg", "Classification wants the answer to stay still. Segmentation wants the mask to <b>move with</b> the object."),
    deck.pic(4, "ilsvrc.png", "ImageNet's error fell from 28% to 2.25% in eight years. From 2012 on, every winner is a CNN."),
    deck.pic(4, "lenet_arch.png", "LeNet-5 as Keras builds it: every block is sized from the layer's real output shape (log scale), not drawn by hand."),
    spec(4, "LeNet-5, 1998: handwritten digits", LENET, "Read it bottom-up. The size keeps falling because there is no padding. tanh throughout &mdash; ReLU had not arrived.", style=True),
    deck.pic(4, "alexnet_arch.png", "AlexNet from the model: 62.4 million weights, and nearly all of them in the three dense layers at the end."),
    spec(4, "AlexNet, 2012: the one that won", ALEX, "16.4% error against the runner-up's 26%, using dropout and data augmentation. <b>VGG</b> (2014) went further with nothing but 3 &times; 3 filters."),
    deck.pic(4, "aug.jpg", "AlexNet's other trick: make more training pictures by shifting, flipping, rotating and relighting the ones you already have."),
    deck.pic(4, "volumes.gif", "The whole of VGG16 as volumes: the picture shrinks 224 to 7 while the depth grows 3 to 512, and 89% of the weights sit at the end."),
    deck.pic(4, "cnn_sees.gif", "How a CNN sees an image, from a real trained VGG16: the photograph as a volume, the 64 filters it learned, ReLU, then what each block responds to."),
    deck.pic(4, "vgg.png", "VGGNet, the 2014 runner-up: no tricks, just 3 &times; 3 filters stacked deep. Simple enough to still be the first thing people copy."),
    deck.pic(4, "inception.gif", "GoogLeNet runs several window sizes side by side. The 1 &times; 1 layers shrink the depth first, so the big windows stay cheap."),
    deck.pic(4, "residual_grad.gif", "Stack plain layers and the gradient fades before it reaches the start. A <b>skip connection</b> gives it a road home."),
    deck.pic(4, "residual.png", "A residual unit: two convolutions, and a wire that adds the input straight to the output."),
    deck.pic(4, "separable.gif", "Which channel talks to which: a regular layer wires every channel to every channel; depthwise keeps R with R; pointwise then mixes them with single numbers."),
    deck.pic(4, "se.gif", "SENet adds a tiny side network that learns which feature maps matter right now, and turns the rest down."),
    deck.pic(5, "gradcam.gif", "Where a trained ResNet18 looks, by Grad-CAM &mdash; and the occlusion test that shows one of its two heatmaps is evidence and the other is not."),
    deck.pic(5, "seg.jpg", "Semantic segmentation labels every pixel &ldquo;coin&rdquo;; instance segmentation says <b>which</b> coin &mdash; so it can count."),
    deck.text(5, "You will rarely train from scratch",
              ["A network trained on a million photos has already learned edges, textures and shapes in its early layers, and none of that is specific to its thousand classes.",
               "Keep those layers, replace the classifier, and train only the replacement: that is <b>transfer learning</b>.",
               "Freeze first and train the new head. Only then unfreeze the top of the base, at a learning rate <b>10 to 100 times lower</b> &mdash; or the fresh head's large gradients wreck the features you borrowed."]),
    deck.pic(5, "transfer.png", "The same two steps on the notebook's flower model: step 1 trains 0.05% of the weights; step 2 trains nearly all of them, twenty times more gently."),
]
deck.build(os.path.join(HERE, "chapter_5.html"), "Chapter 5, Deep Computer Vision with CNNs", slides, parts=5)
