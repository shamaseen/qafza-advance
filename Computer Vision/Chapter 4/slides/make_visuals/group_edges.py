import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "slides_kit"))
import glob
import numpy as np, cv2
from PIL import Image
import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN, MARK_SOFT, FLAG_SOFT

HERE = os.path.dirname(os.path.abspath(__file__))
CH4 = os.path.dirname(os.path.dirname(HERE)) + os.sep          # Chapter 4/, where the session images live
OUT = os.path.join(os.path.dirname(HERE), "images")             # slides/images, what the decks load
W = 960

def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))

# =============================================================== E1 sobel.gif
pill = cv2.cvtColor(cv2.imread(CH4 + "session 3/images/clonazepam_1mg.png"), cv2.COLOR_BGR2GRAY)
gXf = cv2.Sobel(pill, cv2.CV_32F, 1, 0, ksize=3)
gYf = cv2.Sobel(pill, cv2.CV_32F, 0, 1, ksize=3)
KX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
ROWS, COLS = 7, 9
best, pos = -1e9, (0, 0)
for yy in range(10, pill.shape[0] - ROWS - 10, 2):
    for xx in range(10, pill.shape[1] - COLS - 10, 2):
        gx = np.abs(gXf[yy + 1:yy + ROWS - 1, xx + 1:xx + COLS - 1])
        gy = np.abs(gYf[yy + 1:yy + ROWS - 1, xx + 1:xx + COLS - 1])
        score = gx.mean() - gy.mean()
        if score > best:
            best, pos = score, (yy, xx)
PY, PX = pos
patch = pill[PY:PY + ROWS, PX:PX + COLS].astype(int)
gxp = gXf[PY:PY + ROWS, PX:PX + COLS].astype(int)
for r in range(1, ROWS - 1):
    for c in range(1, COLS - 1):
        assert (patch[r - 1:r + 2, c - 1:c + 2] * KX).sum() == gxp[r, c]
vmax = max(np.abs(gxp[1:-1, 1:-1]).max(), 1)

def signed_fill(v):
    return blend(WHITE, FLAG, v / vmax) if v >= 0 else blend(WHITE, MARK, -v / vmax)

interior = [(r, c) for r in range(1, ROWS - 1) for c in range(1, COLS - 1)]
frames = []
CELL = 40
for k, item in enumerate(interior + [None] * 8):
    final = item is None
    r, c = interior[-1] if final else item
    f = Frame(W, 430)
    f.text(24, 22, "cv2.Sobel in x: subtract the left column, add the right column", 22, "bold")
    f.text(24, 52, "cv2.Sobel(gray, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3)  --  real pixels from clonazepam_1mg.png",
           13.5, "mono", QUIET)
    ix, iy = 24, 110
    f.text(ix, iy - 22, "input", 14, "serif", QUIET)
    f.grid(patch, ix, iy, CELL, lambda rr, cc, v: D.gray_fill(v), lambda rr, cc, v: (str(int(v)), D.on_gray(v)),
           px=12.5, line=(150, 160, 166))
    f.rect(ix + (c - 1) * CELL, iy + (r - 1) * CELL, ix + (c + 2) * CELL, iy + (r + 2) * CELL, outline=FLAG, w=3)
    kx, ky = 412, 110
    f.text(kx, ky - 22, "the kernel", 14, "serif", QUIET)
    f.grid(KX, kx, ky, 30, lambda rr, cc, v: blend(WHITE, FLAG, .55) if v > 0 else (blend(WHITE, MARK, .55) if v < 0 else WHITE),
           lambda rr, cc, v: (str(int(v)), INK), px=12)
    win = patch[r - 1:r + 2, c - 1:c + 2]
    prod = win * KX
    px_, py_ = 522, 110
    f.text(px_, py_ - 22, "window x kernel", 14, "serif", QUIET)
    f.grid(prod, px_, py_, 44, lambda rr, cc, v: signed_fill(v * 3 if v else 0) if v else WHITE,
           lambda rr, cc, v: (str(int(v)), INK), px=11)
    total = int(prod.sum())
    f.text(412, 262, "add all nine:", 14, "serif", QUIET)
    f.text(412, 286, "= %d" % total, 18, "monob", FLAG if total > 0 else (MARK if total < 0 else INK))
    ox, oy, oc = 690, 110, 26
    f.text(ox, oy - 22, "|gX| after convertScaleAbs" if final else "gX, the output", 14, "serif", QUIET)
    done = np.zeros_like(gxp); blank = np.ones(gxp.shape, bool)
    for rr, cc in interior[:k + 1]:
        done[rr, cc] = gxp[rr, cc]; blank[rr, cc] = False
    if final:
        shown = np.clip(np.abs(done), 0, 255)
        f.grid(shown, ox, oy, oc, lambda rr, cc, v: FAINT if blank[rr, cc] else D.gray_fill(v),
               lambda rr, cc, v: None if blank[rr, cc] else (str(int(v)), D.on_gray(v)), px=7.5, line=(170, 180, 186))
    else:
        f.grid(done, ox, oy, oc, lambda rr, cc, v: FAINT if blank[rr, cc] else signed_fill(v),
               lambda rr, cc, v: None if blank[rr, cc] else (str(int(v)), INK), px=7.5, line=(170, 180, 186))
        f.rect(ox + c * oc, oy + r * oc, ox + (c + 1) * oc, oy + (r + 1) * oc, outline=FLAG, w=2.5)
    if final:
        f.text(24, 404, "Negative numbers cannot be shown as a picture, so cv2.convertScaleAbs takes the size and caps it at 255.",
               15, "serif", INK)
    else:
        f.text(24, 404, "Dark on the left and bright on the right gives a big positive number (orange); the reverse gives a big negative one (blue); flat gives 0.",
               14, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "sobel.gif"), ms=240)

# =============================================================== E2 sobel_xy.png
absx = cv2.convertScaleAbs(gXf); absy = cv2.convertScaleAbs(gYf)
combined = cv2.addWeighted(absx, 0.5, absy, 0.5, 0)
sx = cv2.convertScaleAbs(cv2.Sobel(pill, cv2.CV_32F, 1, 0, ksize=-1))
sy = cv2.convertScaleAbs(cv2.Sobel(pill, cv2.CV_32F, 0, 1, ksize=-1))
scharr = cv2.addWeighted(sx, 0.5, sy, 0.5, 0)
f = Frame(W, 450)
f.text(24, 22, "x finds vertical edges, y finds horizontal ones, and the two add up", 22, "bold")
f.text(24, 52, "01_opencv_sobel_scharr.py  --  combined = cv2.addWeighted(gX, 0.5, gY, 0.5, 0)", 13.5, "mono", QUIET)
for k, (lab, im, note) in enumerate((("gray", pill, "the input"), ("Sobel X  (dx=1)", absx, "left and right sides light up"),
                                     ("Sobel Y  (dy=1)", absy, "top and bottom light up"), ("combined", combined, "half of each"))):
    x = 24 + k * 230
    f.image(im, x, 80, 216, 162)
    f.text(x + 108, 260, lab, 13, "monob", INK, anchor="ma")
    f.text(x + 108, 280, note, 13, "serif", QUIET, anchor="ma")
def kgrid(K, x, y, cell, lab):
    top = np.abs(K).max()
    f.grid(K, x, y, cell, lambda rr, cc, v: blend(WHITE, FLAG, v / top) if v > 0 else blend(WHITE, MARK, -v / top),
           lambda rr, cc, v: (str(int(v)), INK), px=11)
    f.text(x + cell * 1.5, y + cell * 3 + 16, lab, 12.5, "monob", INK, anchor="ma")
kgrid(KX, 24, 320, 30, "Sobel, ksize=3")
kx_s, ky_s = cv2.getDerivKernels(1, 0, -1)
kgrid((ky_s @ kx_s.T).astype(int), 150, 320, 30, "Scharr, ksize=-1")
f.image(scharr, 290, 316, 128, 96)
f.text(354, 426, "Scharr combined", 12.5, "monob", INK, anchor="ma")
f.text(446, 340, "Run the script with --scharr 1 and it passes ksize=-1,", 15, "serif", INK)
f.text(446, 362, "which swaps in the Scharr kernel: 3 and 10 instead of", 15, "serif", INK)
f.text(446, 384, "1 and 2, a sharper answer for thin, slanted edges.", 15, "serif", INK)
f.im.save(os.path.join(OUT, "sobel_xy.png"), optimize=True)

# =============================================================== E3 orientation.png
coins02 = cv2.cvtColor(cv2.imread(CH4 + "session 3/images/coins02.png"), cv2.COLOR_BGR2GRAY)
gx2 = cv2.Sobel(coins02, cv2.CV_64F, 1, 0); gy2 = cv2.Sobel(coins02, cv2.CV_64F, 0, 1)
mag2 = np.sqrt(gx2 ** 2 + gy2 ** 2)
ori = np.arctan2(gy2, gx2) * (180 / np.pi) % 180
magn = np.clip(mag2 / np.percentile(mag2, 99.5), 0, 1)
hsv = cv2.merge([np.clip(ori, 0, 179).astype(np.uint8), np.full(ori.shape, 255, np.uint8), (magn * 255).astype(np.uint8)])
ori_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
f = Frame(W, 470)
f.text(24, 22, "Magnitude says how strong an edge is; orientation says which way it faces", 22, "bold")
f.text(24, 52, "magnitude = np.sqrt(gX**2 + gY**2)      orientation = np.arctan2(gY, gX) * 180 / np.pi % 180",
       13, "mono", QUIET)
for k, (lab, im, note) in enumerate((("grayscale", coins02, "coins02.png"),
                                     ("magnitude", (magn * 255).astype(np.uint8), "bright = a strong change"),
                                     ("orientation", ori_img, "colour = direction, brightness = strength"))):
    x = 24 + k * 240
    f.image(im, x, 80, 226, 138)
    f.text(x + 113, 236, lab, 13, "monob", INK, anchor="ma")
    f.text(x + 113, 256, note, 12.5, "serif", QUIET, anchor="ma")
# where is the strongest coin edge: zoom there and draw the gradient arrows
score = cv2.boxFilter(mag2, -1, (61, 61), normalize=False)
cyx = np.unravel_index(score.argmax(), score.shape)
cy0 = int(np.clip(cyx[0] - 30, 0, coins02.shape[0] - 60)); cx0 = int(np.clip(cyx[1] - 30, 0, coins02.shape[1] - 60))
crop = coins02[cy0:cy0 + 60, cx0:cx0 + 60]
zx, zy, zs = 760, 80, 176
f.image(crop, zx, zy, zs, zs, nearest=True)
sc = zs / 60
thr = np.percentile(mag2[cy0:cy0 + 60, cx0:cx0 + 60], 80)
for yy in range(3, 60, 6):
    for xx in range(3, 60, 6):
        m = mag2[cy0 + yy, cx0 + xx]
        if m < thr:
            continue
        vx, vy = gx2[cy0 + yy, cx0 + xx] / m, gy2[cy0 + yy, cx0 + xx] / m
        x0, y0 = zx + (xx + .5) * sc, zy + (yy + .5) * sc
        f.arrow(x0 - vx * 7, y0 - vy * 7, x0 + vx * 7, y0 + vy * 7, FLAG, 1.6, 5)
f.text(zx + zs / 2, 276, "zoom: arrows point dark to bright", 12.5, "serif", QUIET, anchor="ma")
bx, by, bw = 24, 318, 520
bar = np.zeros((20, bw, 3), np.uint8)
for xx in range(bw):
    bar[:, xx] = cv2.cvtColor(np.uint8([[[int(xx / bw * 179), 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
f.image(bar, bx, by, bw, 20)
for deg, lab in ((0, "0: points right"), (45, "45"), (90, "90: points down"), (135, "135"), (180, "180 = 0 again")):
    x = bx + deg / 180 * bw
    f.line(x, by + 20, x, by + 26, QUIET, 1)
    f.text(x, by + 40, lab, 12, "mono", INK, anchor="la" if deg == 0 else ("ra" if deg == 180 else "ma"))
f.text(580, 320, "The y axis points down in an image, so 90 degrees", 15, "serif", INK)
f.text(580, 342, "means the brightness increases downwards.", 15, "serif", INK)
f.text(580, 372, "% 180 folds opposite directions together: a dark-", 15, "serif", INK)
f.text(580, 394, "to-bright and a bright-to-dark edge along the same", 15, "serif", INK)
f.text(580, 416, "line get the same colour.", 15, "serif", INK)
f.text(24, 410, "The script shows both with matplotlib's jet colours; here the colour is the", 14, "serif", QUIET)
f.text(24, 430, "direction and the brightness is the magnitude, so flat areas stay dark.", 14, "serif", QUIET)
f.im.save(os.path.join(OUT, "orientation.png"), optimize=True)

# =============================================================== Canny internals
coins = cv2.cvtColor(cv2.imread(CH4 + "session 4/images/coins.png"), cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(coins, (5, 5), 0)
LO, HI = 30, 150

def canny_steps(g, lo, hi):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.abs(gx) + np.abs(gy)                   # OpenCV's default (L2gradient=False)
    ang = np.degrees(np.arctan2(gy, gx)) % 180
    d = np.zeros(mag.shape, np.uint8)
    d[(ang >= 22.5) & (ang < 67.5)] = 1
    d[(ang >= 67.5) & (ang < 112.5)] = 2
    d[(ang >= 112.5) & (ang < 157.5)] = 3
    H, Wd = mag.shape; P = np.pad(mag, 1); nms = np.zeros_like(mag)
    offs = {0: ((0, -1), (0, 1)), 1: ((-1, -1), (1, 1)), 2: ((-1, 0), (1, 0)), 3: ((-1, 1), (1, -1))}
    for kk, ((ay, ax), (by_, bx_)) in offs.items():
        A = P[1 + ay:H + 1 + ay, 1 + ax:Wd + 1 + ax]; B = P[1 + by_:H + 1 + by_, 1 + bx_:Wd + 1 + bx_]
        keep = (d == kk) & (mag > A) & (mag >= B)
        nms[keep] = mag[keep]
    strong = nms > hi; weak = (nms > lo) & ~strong
    n, lab = cv2.connectedComponents((strong | weak).astype(np.uint8), connectivity=8)
    good = np.unique(lab[strong]); good = good[good > 0]
    edges = np.isin(lab, good) & (strong | weak)
    return mag, nms, strong, weak, edges

mag, nms, strong, weak, edges = canny_steps(blur, LO, HI)
ref = cv2.Canny(blur, LO, HI) > 0
IOU = (edges & ref).sum() / (edges | ref).sum()
assert IOU > 0.9, IOU
top = np.percentile(mag, 99.5)
def to8(a): return (np.clip(a / top, 0, 1) * 255).astype(np.uint8)
def colour_th(strong, weak):
    im = np.zeros(strong.shape + (3,), np.uint8)
    im[weak] = (52, 104, 235)          # BGR for the orange flag
    im[strong] = (255, 255, 255)
    return im
dropped = weak & ~edges
final_view = np.zeros(edges.shape + (3,), np.uint8)
final_view[dropped] = (60, 60, 120)
final_view[edges] = (255, 255, 255)

# a 44 x 44 window on an edge with both strong and weak pixels, for the zoom
cand = cv2.boxFilter(weak.astype(np.float32), -1, (44, 44), normalize=False) * (cv2.boxFilter(strong.astype(np.float32), -1, (44, 44), normalize=False) > 20)
zyx = np.unravel_index(cand.argmax(), cand.shape)
zy0 = int(np.clip(zyx[0] - 22, 0, blur.shape[0] - 44)); zx0 = int(np.clip(zyx[1] - 22, 0, blur.shape[1] - 44))
Z = (slice(zy0, zy0 + 44), slice(zx0, zx0 + 44))

STEPS = [("1  blur", "GaussianBlur(gray, (5, 5), 0)", "Smooth first, so specks of noise do not", "look like edges.", blur, blur[Z]),
         ("2  gradient", "Sobel in x and y", "How strongly the brightness changes at", "each pixel: |gX| + |gY|.", to8(mag), to8(mag)[Z]),
         ("3  thin", "non-maximum suppression", "Keep a pixel only if it is stronger than", "its two neighbours across the edge.", to8(nms), to8(nms)[Z]),
         ("4  two thresholds", "strong > 150, weak 30..150", "White: sure edges. Orange: maybe, if", "they turn out to touch a sure one.", colour_th(strong, weak), colour_th(strong, weak)[Z]),
         ("5  hysteresis", "keep weak only if connected", "Weak pixels joined to a strong one stay;", "the rest (dark red) are thrown away.", final_view, final_view[Z])]

frames = []
for k, (name, sub, l1, l2, big, zoom) in enumerate(STEPS):
    f = Frame(W, 470)
    f.text(24, 22, "Inside cv2.Canny(blurred, 30, 150): five steps", 22, "bold")
    f.text(24, 52, "01_opencv_canny.py on coins.png  --  each step drawn from its own output", 13.5, "mono", QUIET)
    f.image(big, 24, 84, 560, 341, nearest=k >= 2)
    zx, zy, zsz = 780, 84, 156
    f.rect(24 + zx0 * 1.6, 84 + zy0 * 1.6, 24 + (zx0 + 44) * 1.6, 84 + (zy0 + 44) * 1.6, outline=FLAG, w=2)
    for j, (nm, sb, *_rest) in enumerate(STEPS):
        y = 96 + j * 30
        on = j == k
        f.text(610, y, nm, 15, "monob" if on else "mono", FLAG if on else (INK if j < k else QUIET))
    f.text(610, 262, sub, 13, "monob", INK)
    f.text(610, 284, l1, 14, "serif", INK)
    f.text(610, 304, l2, 14, "serif", INK)
    f.image(zoom, zx, 326, zsz - 30, zsz - 30, border=FLAG, nearest=True)
    f.text(zx - 10, 326 + 63, "zoom", 12.5, "serif", QUIET, anchor="rm")
    frames.append(f)
f = Frame(W, 470)
f.text(24, 22, "One call does all five", 22, "bold")
f.text(24, 52, "edges = cv2.Canny(blurred, 30, 150)", 14, "mono", QUIET)
f.image(ref.astype(np.uint8) * 255, 24, 84, 560, 341)
f.text(610, 110, "OpenCV's own answer.", 16, "bold", INK)
f.text(610, 140, "The five steps rebuilt by hand", 15, "serif", INK)
f.text(610, 162, "overlap it with an IoU of %.2f." % IOU, 15, "serif", INK)
f.text(610, 200, "The small difference is in how", 15, "serif", QUIET)
f.text(610, 222, "the direction of each edge is", 15, "serif", QUIET)
f.text(610, 244, "rounded before thinning.", 15, "serif", QUIET)
frames.append(f)
D.save_gif(frames, os.path.join(OUT, "canny_steps.gif"), ms=2200)

# =============================================================== E5 hysteresis.gif
cand_all = strong | weak
score = cv2.boxFilter((weak & edges).astype(np.float32), -1, (80, 80), normalize=False) + \
        cv2.boxFilter(dropped.astype(np.float32), -1, (80, 80), normalize=False)
hy, hx = np.unravel_index(score.argmax(), score.shape)
hy0 = int(np.clip(hy - 40, 0, blur.shape[0] - 80)); hx0 = int(np.clip(hx - 40, 0, blur.shape[1] - 80))
S2 = (slice(hy0, hy0 + 80), slice(hx0, hx0 + 80))
st, wk, ca = strong[S2], weak[S2], cand_all[S2]
reached = st.copy()
waves = [reached.copy()]
K8 = np.ones((3, 3), np.uint8)
while True:
    grown = (cv2.dilate(reached.astype(np.uint8), K8) > 0) & ca
    if np.array_equal(grown, reached):
        break
    reached = grown
    waves.append(reached.copy())
pick = sorted(set(np.linspace(0, len(waves) - 1, min(len(waves), 26)).round().astype(int)))
frames = []
for n, idx in enumerate(pick + [pick[-1]] * 3):
    rc = waves[idx]
    last = n >= len(pick)
    view = np.zeros((80, 80, 3), np.uint8)
    view[wk & ~rc] = (40, 40, 110) if last else (52, 104, 235)
    view[wk & rc] = (214, 150, 42)
    view[st] = (255, 255, 255)
    f = Frame(W, 420)
    f.text(24, 22, "Hysteresis: a weak edge survives only if it touches a strong one", 22, "bold")
    f.text(24, 52, "the last step of cv2.Canny, spreading outwards from every strong pixel", 14, "serif", QUIET)
    f.image(view, 24, 80, 320, 320, nearest=True)
    ovx, ovy, ovw, ovh = 666, 214, 270, 164
    f.image(final_view if last else colour_th(strong, weak), ovx, ovy, ovw, ovh)
    f.rect(ovx + hx0 * ovw / 350, ovy + hy0 * ovh / 213, ovx + (hx0 + 80) * ovw / 350, ovy + (hy0 + 80) * ovh / 213, outline=FLAG, w=2)
    f.text(ovx + ovw / 2, ovy + ovh + 16, "where the zoom is", 12, "serif", QUIET, anchor="ma")
    lg = [((255, 255, 255), "strong: above 150, kept for certain", int(st.sum())),
          (MARK, "weak, reached from a strong pixel: kept", int((wk & rc).sum())),
          (FLAG, "weak, not reached yet", int((wk & ~rc).sum()))]
    if last:
        lg[2] = ((110, 40, 40), "weak, never reached: thrown away", int((wk & ~rc).sum()))
    for j, (col, text, cnt) in enumerate(lg):
        y = 106 + j * 34
        f.rect(362, y - 9, 380, y + 9, fill=col, outline=(90, 100, 108))
        f.text(390, y, text, 13, "serif", INK, anchor="lm")
        f.text(390, y + 16, "%d px" % cnt, 12, "mono", QUIET, anchor="lm")
    f.text(362, 222, "step %d of %d" % (min(idx, len(waves) - 1), len(waves) - 1), 14, "monob", INK)
    f.text(362, 290, "A long faint edge is kept when one end", 15, "serif", INK)
    f.text(362, 312, "is strong. A faint speck on its own", 15, "serif", INK)
    f.text(362, 334, "is not -- that is the whole point", 15, "serif", INK)
    f.text(362, 356, "of two thresholds instead of one.", 15, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "hysteresis.gif"), ms=180)

# =============================================================== E6 canny_thresholds.png
f = Frame(W, 400)
f.text(24, 22, "Wide, mid and tight: the same call with three pairs of thresholds", 22, "bold")
f.text(24, 52, "01_opencv_canny.py  --  cv2.Canny(blurred, low, high)", 14, "mono", QUIET)
for k, (lab, lo, hi) in enumerate((("wide", 10, 200), ("mid", 30, 150), ("tight", 240, 250))):
    e = cv2.Canny(blur, lo, hi)
    x = 24 + k * 310
    f.image(e, x, 84, 296, 180)
    f.text(x + 148, 282, "%s   Canny(blurred, %d, %d)" % (lab, lo, hi), 13, "monob", INK, anchor="ma")
    f.text(x + 148, 302, "%d edge pixels" % (e > 0).sum(), 13, "mono", QUIET, anchor="ma")
f.text(24, 342, "high decides where an edge may START.  low decides how far it may RUN.", 16, "bold", INK)
f.text(24, 368, "So wide (10, 200) finds FEWER edge pixels than mid (30, 150): with a high of 200, fewer edges ever start.",
       15, "serif", INK)
f.im.save(os.path.join(OUT, "canny_thresholds.png"), optimize=True)

# =============================================================== E7 auto_canny.png
paths = sorted(glob.glob(CH4 + "session 4/images/*.jpg"))
f = Frame(W, 90 + 3 * 150 + 10)
f.text(24, 22, "auto_canny: pick the thresholds from the image's own median", 22, "bold")
f.text(24, 52, "lower = (1 - 0.33) * median      upper = (1 + 0.33) * median", 14, "mono", QUIET)
cols = ["original", "wide (10, 200)", "tight (225, 250)", "auto"]
for c, lab in enumerate(cols):
    f.text(250 + c * 175 + 80, 84, lab, 13, "monob", INK, anchor="ma")
for r, p in enumerate(paths):
    img = cv2.imread(p); g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    v = np.median(g); lower = int(max(0, (1.0 - 0.33) * v)); upper = int(min(255, (1.0 + 0.33) * v))
    ims = [img, cv2.Canny(g, 10, 200), cv2.Canny(g, 225, 250), cv2.Canny(g, lower, upper)]
    y = 100 + r * 150
    f.text(24, y + 30, os.path.basename(p), 13, "monob", INK)
    f.text(24, y + 52, "median %d" % v, 13, "mono", QUIET)
    f.text(24, y + 72, "auto = (%d, %d)" % (lower, upper), 13, "monob", FLAG)
    for c, im in enumerate(ims):
        h, w = im.shape[:2]; bw, bh = 160, 130
        s = min(bw / w, bh / h); dw, dh = w * s, h * s
        f.image(im, 250 + c * 175 + (bw - dw) / 2, y + (bh - dh) / 2, dw, dh)
f.im.save(os.path.join(OUT, "auto_canny.png"), optimize=True)

# =============================================================== contact sheet
names = ["sobel.gif", "sobel_xy.png", "orientation.png", "canny_steps.gif", "hysteresis.gif", "canny_thresholds.png", "auto_canny.png"]
thumbs = []
for n in names:
    im = Image.open(os.path.join(OUT, n))
    picks = [0, im.n_frames // 2, im.n_frames - 1] if getattr(im, "n_frames", 1) > 1 else [0]
    if n == "canny_steps.gif":
        picks = list(range(im.n_frames))
    for fr in picks:
        im.seek(fr); t = im.convert("RGB"); t.thumbnail((480, 260)); thumbs.append(t)
sheet = Image.new("RGB", (970, 270 * ((len(thumbs) + 1) // 2)), (200, 200, 200))
for k, t in enumerate(thumbs):
    sheet.paste(t, ((k % 2) * 485, (k // 2) * 270))
sheet.save(os.path.join(HERE, "_contact_edges.png"))
for n in names:
    im = Image.open(os.path.join(OUT, n))
    print("%-22s %4d frames  %6.0f KB" % (n, getattr(im, "n_frames", 1), os.path.getsize(os.path.join(OUT, n)) / 1024))
print("sobel patch y=%d x=%d | canny IoU vs cv2 %.3f | hysteresis waves %d | strong %d weak %d dropped %d"
      % (PY, PX, IOU, len(waves), strong.sum(), weak.sum(), dropped.sum()))
