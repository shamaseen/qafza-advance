import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "slides_kit"))
import numpy as np, cv2
from PIL import Image
import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN, MARK_SOFT, FLAG_SOFT

HERE = os.path.dirname(os.path.abspath(__file__))
CH4 = os.path.dirname(os.path.dirname(HERE)) + os.sep          # Chapter 4/, where the session images live
OUT = os.path.join(os.path.dirname(HERE), "images")             # slides/images, what the decks load
W, H = 960, 420
nature = cv2.imread(CH4 + "session 1/images/nature.jpg")
gray = cv2.cvtColor(nature, cv2.COLOR_BGR2GRAY)

# a small patch of real pixel values that crosses an edge: the capybara's back
ROWS, COLS = 7, 9
best, pos = -1, (0, 0)
for yy in range(150, 330, 3):
    for xx in range(100, 520, 3):
        p = gray[yy:yy + ROWS, xx:xx + COLS].astype(int)
        score = np.abs(np.diff(p, axis=1)).max() + np.abs(np.diff(p, axis=0)).max()
        if score > best and p.std() > 25:
            best, pos = score, (yy, xx)
PY, PX = pos
patch = gray[PY:PY + ROWS, PX:PX + COLS].copy()
CELL = 40

def number_grid(f, arr, x, y, cell, highlight=None, blank=None):
    def fill(r, c, v):
        if blank is not None and blank[r, c]:
            return FAINT
        return D.gray_fill(v)
    def txt(r, c, v):
        if blank is not None and blank[r, c]:
            return None
        return (str(int(v)), D.on_gray(v))
    f.grid(arr, x, y, cell, fill, txt, px=12.5, line=(150, 160, 166))
    if highlight:
        r, c, s = highlight
        f.rect(x + c * cell, y + r * cell, x + (c + s) * cell, y + (r + s) * cell, outline=FLAG, w=3)

def window_gif(kind, name):
    if kind == "average":
        source = patch
        result = cv2.blur(source, (3, 3))
    else:
        source = patch.copy()
        source[2, 3] = 255            # a grain of salt
        source[4, 6] = 0              # and a grain of pepper
        result = cv2.medianBlur(source, 3)
    interior = [(r, c) for r in range(1, ROWS - 1) for c in range(1, COLS - 1)]
    frames = []
    for k, (r, c) in enumerate(interior):
        f = Frame(W, H)
        if kind == "average":
            f.text(24, 22, "cv2.blur: every pixel becomes the average of its window", 22, "bold")
            f.text(24, 52, "cv2.blur(image, (3, 3))  --  real pixel values from nature.jpg", 14, "mono", QUIET)
        else:
            f.text(24, 22, "cv2.medianBlur: sort the window, keep the middle one", 22, "bold")
            f.text(24, 52, "cv2.medianBlur(image, 3)  --  the same patch, with one salt (255) and one pepper (0) pixel",
                   14, "mono", QUIET)
        ix, iy = 24, 104
        f.text(ix, iy - 24, "input", 14, "serif", QUIET)
        number_grid(f, source, ix, iy, CELL, highlight=(r - 1, c - 1, 3))
        win = source[r - 1:r + 2, c - 1:c + 2].astype(int)
        vals = win.ravel()
        mx = 400
        if kind == "average":
            f.text(mx, iy + 6, "add the nine numbers:", 14, "serif", QUIET)
            f.text(mx, iy + 30, " + ".join(str(v) for v in vals[:5]) + " +", 12.5, "mono", INK)
            f.text(mx, iy + 50, " + ".join(str(v) for v in vals[5:]), 12.5, "mono", INK)
            f.text(mx, iy + 78, "= %d,  divided by 9 = %.1f" % (vals.sum(), vals.sum() / 9), 14, "monob", INK)
            f.text(mx, iy + 104, "rounded: %d" % result[r, c], 15, "monob", FLAG)
        else:
            srt = np.sort(vals)
            f.text(mx, iy + 6, "the nine numbers, sorted:", 14, "serif", QUIET)
            for j, v in enumerate(srt):
                bx = mx + j * 42
                f.rect(bx, iy + 32, bx + 38, iy + 68, fill=D.gray_fill(v), outline=FLAG if j == 4 else (150, 160, 166), w=3 if j == 4 else 1)
                f.text(bx + 19, iy + 50, str(v), 12, "mono", D.on_gray(v), anchor="mm")
            f.text(mx + 4 * 42 + 19, iy + 80, "middle", 13, "monob", FLAG, anchor="ma")
            f.text(mx, iy + 112, "median: %d      (an average would give %.0f)" % (srt[4], vals.mean()), 14, "monob", INK)
        done = np.zeros_like(result); blank = np.ones(result.shape, bool)
        for rr, cc in interior[:k + 1]:
            done[rr, cc] = result[rr, cc]; blank[rr, cc] = False
        ox = 400
        oy = iy + 166
        f.text(ox, oy - 22, "output", 14, "serif", QUIET)
        sub = 21
        f.grid(done, ox, oy, sub, lambda rr, cc, v: FAINT if blank[rr, cc] else D.gray_fill(v),
               lambda rr, cc, v: None if blank[rr, cc] else (str(int(v)), D.on_gray(v)), px=8, line=(150, 160, 166))
        f.rect(ox + c * sub, oy + r * sub, ox + (c + 1) * sub, oy + (r + 1) * sub, outline=FLAG, w=2.5)
        if kind == "average":
            f.text(690, oy + 20, "Every neighbour gets", 15, "serif", INK)
            f.text(690, oy + 42, "the same vote, so a sharp", 15, "serif", INK)
            f.text(690, oy + 64, "edge is smeared into its", 15, "serif", INK)
            f.text(690, oy + 86, "neighbours.", 15, "serif", INK)
        else:
            f.text(690, oy + 20, "A 255 or a 0 is never the", 15, "serif", INK)
            f.text(690, oy + 42, "middle of its window, so", 15, "serif", INK)
            f.text(690, oy + 64, "salt and pepper vanish", 15, "serif", INK)
            f.text(690, oy + 86, "instead of being smeared.", 15, "serif", INK)
        frames.append(f)
    frames += [frames[-1]] * 6
    D.save_gif(frames, os.path.join(OUT, name), ms=260)

window_gif("average", "average.gif")
window_gif("median", "median.gif")

# ---------------------------------------------------------------- C3 gaussian weights
g5 = cv2.getGaussianKernel(5, 0)
Kg = g5 @ g5.T
Kb = np.full((5, 5), 1 / 25)
f = Frame(W, 460)
f.text(24, 22, "Same window, different votes: the Gaussian trusts the centre most", 22, "bold")
f.text(24, 52, "cv2.GaussianBlur(image, (5, 5), 0)  --  0 lets OpenCV pick the spread from the size", 14, "mono", QUIET)
for k, (lab, K) in enumerate((("cv2.blur: every weight 0.04", Kb), ("cv2.GaussianBlur: from getGaussianKernel(5, 0)", Kg))):
    x = 24 + k * 270
    top = Kg.max()
    f.grid(K, x, 96, 46, lambda r, c, v: (int(255 - v / top * 190), int(255 - v / top * 130), 255),
           lambda r, c, v: ("%.3f" % v, INK), px=11)
    f.text(x + 115, 346, lab, 12.5, "serif", INK, anchor="ma")
crop = nature[120:330, 80:400]
bl = cv2.blur(crop, (9, 9)); gb = cv2.GaussianBlur(crop, (9, 9), 0)
f.image(bl, 580, 96, 170, 112); f.text(665, 222, "blur 9 x 9", 12.5, "monob", INK, anchor="ma")
f.image(gb, 770, 96, 170, 112); f.text(855, 222, "GaussianBlur 9 x 9", 12.5, "monob", INK, anchor="ma")
f.image(crop, 675, 240, 170, 112); f.text(760, 366, "the original", 12.5, "serif", QUIET, anchor="ma")
f.text(24, 400, "The middle weight is 0.141, three and a half times the box's 0.04, and the corners almost vanish.", 15, "serif", INK)
f.text(24, 424, "Nearby pixels decide the answer, so edges stay a little crisper at the same window size.", 15, "serif", INK)
f.im.save(os.path.join(OUT, "gaussian_weights.png"), optimize=True)

# ---------------------------------------------------------------- C4 bilateral weights
rng = np.random.default_rng(0)
edge = np.full((11, 11), 60.0); edge[:, 6:] = 200.0
edge += rng.normal(0, 6, edge.shape)
cy, cx = 5, 4                      # a pixel on the dark side, two steps from the edge
sigma_space, sigma_color = 21.0, 41.0
yy, xx = np.mgrid[:11, :11]
w_space = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (sigma_space / 7) ** 2))
w_color = np.exp(-((edge - edge[cy, cx]) ** 2) / (2 * sigma_color ** 2))
w_total = w_space * w_color
f = Frame(W, 470)
f.text(24, 22, "cv2.bilateralFilter: near AND similar, or it does not get a vote", 22, "bold")
f.text(24, 52, "cv2.bilateralFilter(image, d, sigmaColor, sigmaSpace)", 14, "mono", QUIET)
heat = lambda top: (lambda r, c, v: (int(255 - v / top * 200), int(255 - v / top * 140), 255))
panels = [("the pixels (an edge)", edge, lambda r, c, v: D.gray_fill(v)),
          ("closeness", w_space, heat(w_space.max())),
          ("similar colour", w_color, heat(w_color.max())),
          ("the final votes", w_total, heat(w_total.max()))]
for k, (lab, arr, fill) in enumerate(panels):
    x = 24 + k * 234
    f.grid(arr, x, 96, 19, fill, line=(210, 216, 220))
    f.rect(x + cx * 19, 96 + cy * 19, x + (cx + 1) * 19, 96 + (cy + 1) * 19, outline=FLAG, w=2.5)
    f.text(x + 104, 320, lab, 14, "bold" if k == 3 else "serif", INK, anchor="ma")
    if k < 3:
        f.text(x + 222, 200, "x" if k else "", 22, "serif", QUIET, anchor="mm")
f.text(24, 352, "The circled pixel sits just left of a bright edge. Closeness alone would let the bright side vote;", 15, "serif", INK)
f.text(24, 374, "the colour check gives those pixels almost no weight, so the average never crosses the edge.", 15, "serif", INK)
for k, (d, sc, ss) in enumerate(((11, 21, 7), (11, 41, 21), (11, 61, 39))):
    pass
f.text(24, 410, "sigmaSpace: how far away still counts.   sigmaColor: how different a colour may be and still count.", 15, "mono", QUIET)
f.text(24, 434, "d: the window's diameter. Bigger sigmaColor blurs across more edges.", 15, "mono", QUIET)
f.im.save(os.path.join(OUT, "bilateral.png"), optimize=True)

# ---------------------------------------------------------------- C5 compare
crop = nature[100:340, 60:420]
panels = [("the original", crop), ("blur (9, 9)", cv2.blur(crop, (9, 9))),
          ("GaussianBlur (9, 9)", cv2.GaussianBlur(crop, (9, 9), 0)),
          ("medianBlur 9", cv2.medianBlur(crop, 9)),
          ("bilateral 11, 41, 21", cv2.bilateralFilter(crop, 11, 41, 21))]
f = Frame(W, 290)
f.text(24, 22, "Four blurs, the same photo, the settings from 02_smoothing_blurring.py", 22, "bold")
for k, (lab, im) in enumerate(panels):
    x = 24 + k * 184
    f.image(im, x, 64, 172, 115)
    f.text(x + 86, 196, lab, 12.5, "monob", INK, anchor="ma")
notes = ["for reference", "soft everywhere", "softer, edges hold", "blotchy, edges sharp", "flat areas smooth, edges kept"]
for k, n in enumerate(notes):
    f.text(24 + k * 184 + 86, 218, n, 12.5, "serif", QUIET, anchor="ma")
f.im.save(os.path.join(OUT, "blur_compare.png"), optimize=True)

# ---------------------------------------------------------------- C6 sharpen
SHARP = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
crop = nature[100:340, 60:420]
sharp = cv2.filter2D(crop, -1, SHARP)
f = Frame(W, 340)
f.text(24, 22, "Sharpen: the same window, with numbers that exaggerate", 22, "bold")
f.image(crop, 24, 64, 360, 240)
f.text(204, 316, "the original", 13, "serif", QUIET, anchor="ma")
f.grid(SHARP, 420, 110, 40, lambda r, c, v: (255, 238, 228) if v > 0 else ((226, 236, 250) if v < 0 else WHITE),
       lambda r, c, v: (str(int(v)), INK), px=15)
f.text(480, 252, "centre x 5,", 14, "serif", INK, anchor="ma")
f.text(480, 272, "each neighbour -1", 14, "serif", INK, anchor="ma")
f.image(sharp, 576, 64, 360, 240)
f.text(756, 316, "cv2.filter2D(image, -1, kernel)", 13, "mono", INK, anchor="ma")
f.im.save(os.path.join(OUT, "sharpen.png"), optimize=True)

# ---------------------------------------------------------------- contact sheet
names = ["average.gif", "median.gif", "gaussian_weights.png", "bilateral.png", "blur_compare.png", "sharpen.png"]
thumbs = []
for n in names:
    im = Image.open(os.path.join(OUT, n))
    picks = [0, im.n_frames // 2, im.n_frames - 1] if getattr(im, "n_frames", 1) > 1 else [0]
    for fr in picks:
        im.seek(fr); t = im.convert("RGB"); t.thumbnail((480, 250)); thumbs.append(t)
sheet = Image.new("RGB", (970, 260 * ((len(thumbs) + 1) // 2)), (200, 200, 200))
for k, t in enumerate(thumbs):
    sheet.paste(t, ((k % 2) * 485, (k // 2) * 260))
sheet.save(os.path.join(HERE, "_contact_blur.png"))
print("patch at y=%d x=%d, std %.0f" % (PY, PX, patch.std()))
for n in names:
    im = Image.open(os.path.join(OUT, n))
    print("%-22s %4d frames  %6.0f KB" % (n, getattr(im, "n_frames", 1), os.path.getsize(os.path.join(OUT, n)) / 1024))
print("gaussian centre weight %.4f, corner %.4f" % (Kg[2, 2], Kg[0, 0]))
print("bilateral: bright-side total vote share %.1f%% (closeness alone %.1f%%)"
      % (w_total[:, 6:].sum() / w_total.sum() * 100, w_space[:, 6:].sum() / w_space.sum() * 100))

# ------------------------------------------------- C2b the Gaussian, pixel by pixel
# The same sliding window as cv2.blur, but each neighbour's vote is its Gaussian
# weight. Every sum is checked against cv2.GaussianBlur before it is drawn.
G1 = cv2.getGaussianKernel(5, 0)
GK = G1 @ G1.T                                    # the 5 x 5 weights OpenCV uses
BOX5 = np.full((5, 5), 1 / 25)
gauss_out = cv2.GaussianBlur(patch, (5, 5), 0)
box_out = cv2.blur(patch, (5, 5))
inner = [(r, c) for r in range(2, ROWS - 2) for c in range(2, COLS - 2)]
frames = []
for k, (r, c) in enumerate(inner):
    win = patch[r - 2:r + 3, c - 2:c + 3].astype(float)
    hand = float((win * GK).sum())
    real = float(gauss_out[r, c])
    assert abs(hand - real) <= 1, (r, c, hand, real)      # our arithmetic is OpenCV's
    f = Frame(W, 580)
    f.text(24, 22, "cv2.GaussianBlur: the same window, but the middle counts most", 22, "bold")
    f.text(24, 52, "cv2.GaussianBlur(image, (5, 5), 0)  --  the same real pixels from nature.jpg", 14, "mono", QUIET)
    ix, iy = 24, 104
    f.text(ix, iy - 24, "input", 14, "serif", QUIET)
    number_grid(f, patch, ix, iy, CELL, highlight=(r - 2, c - 2, 5))

    wx = 420
    f.text(wx, iy - 24, "the weights", 13, "serif", QUIET)
    top = GK.max()
    f.grid(GK, wx, iy, 44,
           lambda rr, cc, v: (int(255 - v / top * 190), int(255 - v / top * 130), 255),
           lambda rr, cc, v: ("%.3f" % v, INK), px=10.5)
    f.text(wx, iy + 232, "cv2.getGaussianKernel(5, 0):", 13, "mono", QUIET)
    f.text(wx, iy + 254, "centre %.3f, corner %.3f, %.0fx more say" % (GK[2, 2], GK[0, 0], GK[2, 2] / GK[0, 0]),
           13, "monob", INK)

    ax = 660
    f.text(ax, iy - 24, "multiply and add all 25", 13, "serif", QUIET)
    for j, (rr, cc) in enumerate(((2, 2), (2, 1), (1, 2))):
        f.text(ax, iy + 8 + j * 22, "%.3f x %3d" % (GK[rr, cc], win[rr, cc]), 13, "mono", INK)
    f.text(ax, iy + 8 + 3 * 22, "   ... 22 more", 13, "mono", QUIET)
    f.text(ax, iy + 108, "= %.1f  ->  %d" % (hand, round(hand)), 18, "bold", MARK)
    f.text(ax, iy + 136, "cv2 gives %d, the same" % real, 13, "monob", GREEN)
    f.text(ax, iy + 172, "a flat 5 x 5 average", 13, "serif", QUIET)
    f.text(ax, iy + 194, "would give %d" % box_out[r, c], 13, "monob", FLAG)

    done = np.zeros_like(gauss_out); blank = np.ones(gauss_out.shape, bool)
    for rr, cc in inner[:k + 1]:
        done[rr, cc] = gauss_out[rr, cc]; blank[rr, cc] = False
    ox, oy = 24, iy + 300
    f.text(ox, oy - 22, "output", 14, "serif", QUIET)
    sub = 21
    f.grid(done, ox, oy, sub, lambda rr, cc, v: FAINT if blank[rr, cc] else D.gray_fill(v),
           lambda rr, cc, v: None if blank[rr, cc] else (str(int(v)), D.on_gray(v)), px=8, line=(150, 160, 166))
    f.rect(ox + c * sub, oy + r * sub, ox + (c + 1) * sub, oy + (r + 1) * sub, outline=FLAG, w=2.5)
    f.text(250, oy + 4, "Close neighbours count more, so an edge is", 15, "serif", INK)
    f.text(250, oy + 28, "softened without being smeared as flat as", 15, "serif", INK)
    f.text(250, oy + 52, "cv2.blur makes it. That is the whole difference.", 15, "serif", INK)
    frames.append(f)
frames += [frames[-1]] * 4
D.save_gif(frames, os.path.join(OUT, "gaussian.gif"), ms=420)
print("gaussian.gif: centre weight %.3f, corner %.3f, checked against cv2 on %d pixels"
      % (GK[2, 2], GK[0, 0], len(inner)))
