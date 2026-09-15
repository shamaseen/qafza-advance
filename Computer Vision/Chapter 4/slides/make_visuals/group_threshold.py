import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "slides_kit"))
import numpy as np, cv2
from PIL import Image
import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN, MARK_SOFT

HERE = os.path.dirname(os.path.abspath(__file__))
CH4 = os.path.dirname(os.path.dirname(HERE)) + os.sep          # Chapter 4/, where the session images live
OUT = os.path.join(os.path.dirname(HERE), "images")             # slides/images, what the decks load
W, H = 960, 420

def gray_blur(path):
    return cv2.GaussianBlur(cv2.cvtColor(cv2.imread(CH4 + path), cv2.COLOR_BGR2GRAY), (7, 7), 0)

# ---------------------------------------------------------------- A1 sweep --
dice = gray_blur("session 2/images/image.png")
hist = np.bincount(dice.ravel(), minlength=256)
hs = np.sqrt(hist) / np.sqrt(hist).max()

def histogram(f, x, y, w, h, T, split=True):
    f.rect(x, y, x + w, y + h, fill=WHITE, outline=RULE)
    bw = w / 256
    for v in range(256):
        if hs[v] <= 0:
            continue
        col = MARK if (split and v > T) else (178, 188, 195)
        f.rect(x + v * bw, y + h - hs[v] * (h - 6), x + (v + 1) * bw, y + h, fill=col)
    tx = x + (T + .5) * bw
    f.line(tx, y - 6, tx, y + h, FLAG, 2)
    f.text(tx, y - 8, "T = %d" % T, 13, "monob", FLAG, anchor="ms")
    for tick in (0, 128, 255):
        f.text(x + tick * bw, y + h + 14, str(tick), 11, "mono", QUIET, anchor="ma")

sweep = list(range(30, 236, 8)) + [200] * 8 + list(range(200, 29, -12))
frames = []
for T in sweep:
    _, out = cv2.threshold(dice, T, 255, cv2.THRESH_BINARY)
    f = Frame(W, H)
    f.text(24, 22, "One question for every pixel: is it brighter than T?", 22, "bold")
    f.text(24, 52, "cv2.threshold(blurred, T, 255, cv2.THRESH_BINARY)", 14, "mono", QUIET)
    f.text(24, 96, "the blurred photo", 14, "serif", QUIET)
    f.image(dice, 24, 116, 290, 201)
    f.text(338, 96, "its histogram: how many pixels have each value", 14, "serif", QUIET)
    histogram(f, 338, 142, 284, 156, T)
    f.text(646, 96, "the answer", 14, "serif", QUIET)
    f.image(out, 646, 116, 290, 201)
    share = (out > 0).mean()
    f.text(338, 336, "blue bars: brighter than T, so white", 15, "serif", INK)
    f.text(646, 336, "white: %d%% of the picture" % round(share * 100), 15, "serif", INK)
    if T == 200:
        f.rect(22, 364, 938, 404, fill=MARK_SOFT, r=4)
        f.text(36, 384, "the session script uses T = 200: only the brightest letters on the dice survive", 16, "serif", INK, anchor="lm")
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "thr_sweep.gif"), ms=110)

# ---------------------------------------------------------------- A2 types --
TYPES = [("THRESH_BINARY", "above T becomes 255,", "the rest 0"),
         ("THRESH_BINARY_INV", "above T becomes 0,", "the rest 255"),
         ("THRESH_TRUNC", "above T is cut down", "to T; below untouched"),
         ("THRESH_TOZERO", "below T becomes 0;", "above keeps its value"),
         ("THRESH_TOZERO_INV", "above T becomes 0;", "below keeps its value")]
ramp = np.tile(np.arange(256, dtype=np.uint8), (1, 1))

def types_frame(T):
    f = Frame(W, H)
    f.text(24, 22, "Five flags, five answers to the same question", 22, "bold")
    f.text(24, 52, "cv2.threshold(image, T, 255, flag)   --   each graph shows what one input value becomes",
           14, "mono", QUIET)
    cw, gap, x0 = 178, 12, 20
    for k, (name, l1, l2) in enumerate(TYPES):
        x = x0 + k * (cw + gap)
        flag = getattr(cv2, name)
        _, r = cv2.threshold(ramp, T, 255, flag)
        f.text(x + cw / 2, 88, name, 11.5, "monob", INK, anchor="mm")
        gx, gy, gw, gh = x + 18, 104, cw - 26, 108
        f.rect(gx, gy, gx + gw, gy + gh, fill=WHITE, outline=RULE)
        tx = gx + T / 255 * gw
        for yy in range(int(gy), int(gy + gh), 6):
            f.line(tx, yy, tx, yy + 3, FLAG, 1)
        pts = [(gx + v / 255 * gw, gy + gh - r[0, v] / 255 * gh) for v in range(256)]
        f.poly(pts, MARK, 2.4)
        f.text(gx - 4, gy + 4, "255", 9.5, "mono", QUIET, anchor="ra")
        f.text(gx - 4, gy + gh, "0", 9.5, "mono", QUIET, anchor="rs")
        f.text(gx + gw / 2, gy + gh + 13, "input value", 10.5, "serif", QUIET, anchor="ma")
        f.text(x + cw / 2, 250, l1, 12.5, "serif", INK, anchor="ma")
        f.text(x + cw / 2, 266, l2, 12.5, "serif", INK, anchor="ma")
        f.image(np.tile(ramp, (14, 1)), x + 4, 292, cw - 8, 12, border=None)
        f.image(np.tile(r, (14, 1)), x + 4, 306, cw - 8, 12, border=None)
        _, im = cv2.threshold(dice, T, 255, flag)
        f.image(im, x + 14, 326, cw - 28, round((cw - 28) * 220 / 318))
    f.text(W - 22, 22, "T = %d" % T, 22, "monob", FLAG, anchor="ra")
    return f

frames = [types_frame(T) for T in list(range(60, 201, 10)) + list(range(180, 59, -20))]
D.save_gif(frames, os.path.join(OUT, "thr_types.gif"), ms=180)

# ---------------------------------------------------------------- A3 otsu ---
coins = gray_blur("session 2/images/coins01.png")
T_cv, _ = cv2.threshold(coins, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
ch = np.bincount(coins.ravel(), minlength=256).astype(float)
p = ch / ch.sum(); vals = np.arange(256)
omega = np.cumsum(p); mu = np.cumsum(p * vals); mu_t = mu[-1]
with np.errstate(divide="ignore", invalid="ignore"):
    between = np.nan_to_num((mu_t * omega - mu) ** 2 / (omega * (1 - omega)))
best = int(between.argmax())
assert best == int(T_cv), (best, T_cv)
chs = np.sqrt(ch) / np.sqrt(ch).max()

def otsu_frame(T, final=False):
    f = Frame(W, H)
    f.text(24, 22, "Otsu tries every T and keeps the one that splits the histogram best", 22, "bold")
    f.text(24, 52, "cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)", 14, "mono", QUIET)
    f.image(coins, 24, 96, 196, 172)
    _, res = cv2.threshold(coins, T, 255, cv2.THRESH_BINARY_INV)
    f.image(res, 232, 96, 196, 172)
    f.text(122, 284, "the photo", 13, "serif", QUIET, anchor="ma")
    f.text(330, 284, "split at T = %d" % T, 13, "serif", GREEN if final else QUIET, anchor="ma")
    hx, hy, hw, hh = 470, 96, 466, 120
    f.rect(hx, hy, hx + hw, hy + hh, fill=WHITE, outline=RULE)
    bw = hw / 256
    for v in range(256):
        if chs[v] > 0:
            f.rect(hx + v * bw, hy + hh - chs[v] * (hh - 6), hx + (v + 1) * bw, hy + hh,
                   fill=(120, 150, 190) if v <= T else (206, 214, 220))
    w0 = omega[T]
    if 0 < w0 < 1:
        m0 = mu[T] / w0; m1 = (mu_t - mu[T]) / (1 - w0)
        for m, lab in ((m0, "dark group"), (m1, "bright group")):
            mx = hx + m * bw
            f.line(mx, hy + 4, mx, hy + hh, INK, 1.2)
            f.text(mx, hy + hh + 14, lab, 11, "serif", INK, anchor="ra" if mx > hx + hw - 50 else "ma")
    tx = hx + (T + .5) * bw
    f.line(tx, hy - 6, tx, hy + hh, GREEN if final else FLAG, 2)
    f.text(tx, hy - 9, "T = %d" % T, 12.5, "monob", GREEN if final else FLAG, anchor="ms")
    f.text(hx, hy - 24, "histogram (square-root scale)", 12, "serif", QUIET)
    vx, vy, vw, vh = 470, 262, 466, 110
    f.rect(vx, vy, vx + vw, vy + vh, fill=WHITE, outline=RULE)
    f.text(vx, vy - 10, "how far apart the two groups are, for every T tried so far", 12, "serif", QUIET)
    top = between.max()
    pts = [(vx + t * bw, vy + vh - between[t] / top * (vh - 8)) for t in range(0, T + 1)]
    if len(pts) > 1:
        f.poly(pts, MARK, 2.2)
    run = int(between[:T + 1].argmax())
    f.dot(vx + run * bw, vy + vh - between[run] / top * (vh - 8), 4.5, GREEN)
    f.text(24, 318, "Otsu scores each T by how far apart", 15, "serif", INK)
    f.text(24, 338, "the two groups' averages sit, weighted", 15, "serif", INK)
    f.text(24, 358, "by how many pixels each group holds.", 15, "serif", INK)
    if final:
        f.rect(22, 378, 440, 410, fill=(221, 240, 228), r=4)
        f.text(34, 394, "best score at T = %d  --  the T OpenCV returns" % best, 15, "bold", INK, anchor="lm")
    else:
        f.text(24, 394, "best so far: T = %d" % run, 15, "mono", GREEN)
    return f

frames = [otsu_frame(T) for T in range(8, 250, 6)] + [otsu_frame(best, final=True)] * 12
D.save_gif(frames, os.path.join(OUT, "otsu.gif"), ms=100)

# ---------------------------------------------------------------- A4 adaptive
book = gray_blur("session 2/images/book.jpeg")
BS, C = 21, 10
mean = cv2.boxFilter(book, cv2.CV_8U, (BS, BS), normalize=True, borderType=cv2.BORDER_REPLICATE | cv2.BORDER_ISOLATED)
adapt = cv2.adaptiveThreshold(book, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, BS, C)
assert np.array_equal(adapt, np.where(book.astype(int) - mean.astype(int) > -C, 0, 255).astype(np.uint8))

S = 300 / 300           # book is 300x300, drawn at 300 px
path_pts = []
rows = list(range(24, 290, 44))
for n, yy in enumerate(rows):
    xs = list(range(24, 290, 38))
    path_pts += [(xx, yy) for xx in (xs if n % 2 == 0 else xs[::-1])]

def adaptive_frame(k, reveal_all=False):
    cx, cy = path_pts[min(k, len(path_pts) - 1)]
    f = Frame(W, H)
    f.text(24, 22, "Adaptive threshold: a different T for every neighbourhood", 22, "bold")
    f.text(24, 52, "cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 10)",
           12.5, "mono", QUIET)
    ix, iy = 24, 90
    f.image(book, ix, iy, 300, 300)
    h = BS // 2
    f.rect(ix + (cx - h) * S, iy + (cy - h) * S, ix + (cx + h + 1) * S, iy + (cy + h + 1) * S, outline=FLAG, w=2.2)
    f.dot(ix + cx * S, iy + cy * S, 2.5, FLAG)
    zx, zy, zs = 350, 90, 150
    y0, y1, x0, x1 = max(cy - h, 0), cy + h + 1, max(cx - h, 0), cx + h + 1
    f.image(book[y0:y1, x0:x1], zx, zy, zs, zs, border=FLAG, nearest=True)
    cell = zs / BS
    f.rect(zx + h * cell, zy + h * cell, zx + (h + 1) * cell, zy + (h + 1) * cell, outline=FLAG, w=2)
    f.text(zx, zy + zs + 18, "the 21 x 21 window", 12.5, "serif", QUIET)
    v, m = int(book[cy, cx]), int(mean[cy, cx])
    t = m - C
    ink = v <= t
    lines = [("average of the window", "%d" % m), ("T = average - C", "%d - 10 = %d" % (m, t)),
             ("this pixel", "%d" % v)]
    ty = 290
    for lab, val in lines:
        f.text(350, ty, lab, 14, "serif", QUIET)
        f.text(520, ty, val, 14, "monob", INK)
        ty += 22
    verdict = "darker than T: ink (white)" if ink else "not darker than T: paper (black)"
    f.text(350, ty + 6, verdict, 15, "bold", FLAG if ink else INK)
    ox, oy = 636, 90
    shown = np.zeros_like(adapt)
    if reveal_all:
        shown = adapt
    else:
        band = cy + h
        shown[:max(band - 44, 0)] = adapt[:max(band - 44, 0)]
        rowband = slice(max(band - 44, 0), band + 1)
        n = rows.index(cy)
        cols = slice(0, cx + 1) if n % 2 == 0 else slice(cx, None)
        shown[rowband, cols] = adapt[rowband, cols]
    f.image(shown, ox, oy, 300, 300)
    f.text(ox, oy + 306, "the answer, built one neighbourhood at a time", 12.5, "serif", QUIET)
    return f

frames = [adaptive_frame(k) for k in range(len(path_pts))] + [adaptive_frame(len(path_pts) - 1, reveal_all=True)] * 10
D.save_gif(frames, os.path.join(OUT, "adaptive.gif"), ms=140)

# ---------------------------------------------------------------- A5 compare
T_simple = 100
_, simple = cv2.threshold(book, T_simple, 255, cv2.THRESH_BINARY_INV)
T_otsu, otsu_b = cv2.threshold(book, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
gauss = cv2.adaptiveThreshold(book, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 4)
panels = [("original, blurred", book, None), ("simple, T = 100", simple, None), ("Otsu, T = %d" % T_otsu, otsu_b, None),
          ("adaptive MEAN_C, 21, 10", adapt, None), ("adaptive GAUSSIAN_C, 21, 4", gauss, None)]
f = Frame(W, 330)
f.text(24, 22, "One T for the page cannot work when the light is uneven", 22, "bold")
q = lambda im, sl: round((im[sl] > 0).mean() * 100)
TL, BR = (slice(0, 150), slice(0, 150)), (slice(150, 300), slice(150, 300))
for k, (lab, im, _) in enumerate(panels):
    x = 24 + k * 184
    f.image(im, x, 70, 172, 172)
    f.text(x + 86, 256, lab, 12, "serif", INK, anchor="ma")
    if k:
        f.text(x + 86, 276, "dark corner %d%% ink" % q(im, TL), 12, "mono", FLAG if q(im, TL) > 60 else QUIET, anchor="ma")
        f.text(x + 86, 294, "bright corner %d%% ink" % q(im, BR), 12, "mono", FLAG if q(im, BR) < 3 else QUIET, anchor="ma")
f.im.save(os.path.join(OUT, "adaptive_compare.png"), optimize=True)

# ---------------------------------------------------------------- A6 params
f = Frame(W, 520)
f.text(24, 22, "blockSize decides how local, C decides how strict", 22, "bold")
f.text(24, 50, "ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV on the same page", 14, "serif", QUIET)
for c, Cv in enumerate((0, 10, 20)):
    f.text(330 + c * 210 + 90, 88, "C = %d" % Cv, 15, "monob", INK, anchor="mm")
for r, bs in enumerate((5, 21, 61)):
    f.text(310, 110 + r * 120 + 55, "blockSize = %d" % bs, 15, "monob", INK, anchor="rm")
    for c, Cv in enumerate((0, 10, 20)):
        im = cv2.adaptiveThreshold(book, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, bs, Cv)
        f.image(im, 330 + c * 210, 110 + r * 120, 180, 110)
f.text(24, 478, "A small block only sees the edges of each stroke. C = 0 turns the paper grain into speckle;", 15, "serif", INK)
f.text(24, 500, "a bigger C is stricter, so only pixels clearly darker than their neighbours count as ink.", 15, "serif", INK)
f.im.save(os.path.join(OUT, "adaptive_params.png"), optimize=True)

# ---------------------------------------------------------------- contact sheet
names = ["thr_sweep.gif", "thr_types.gif", "otsu.gif", "adaptive.gif", "adaptive_compare.png", "adaptive_params.png"]
thumbs = []
for n in names:
    im = Image.open(os.path.join(OUT, n))
    picks = [0, im.n_frames // 2, im.n_frames - 1] if getattr(im, "n_frames", 1) > 1 else [0]
    for fr in picks:
        im.seek(fr)
        t = im.convert("RGB"); t.thumbnail((480, 240)); thumbs.append((n + " #%d" % fr, t))
sheet = Image.new("RGB", (970, 250 * ((len(thumbs) + 1) // 2)), (200, 200, 200))
for k, (lab, t) in enumerate(thumbs):
    sheet.paste(t, ((k % 2) * 485, (k // 2) * 250))
sheet.save(os.path.join(HERE, "_contact_threshold.png"))
for n in names:
    im = Image.open(os.path.join(OUT, n))
    print("%-22s %4d frames  %6.0f KB" % (n, getattr(im, "n_frames", 1), os.path.getsize(os.path.join(OUT, n)) / 1024))
print("otsu T =", best)
