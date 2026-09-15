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

# ---------------------------------------------------------------- B1 kernels
f = Frame(W, 300)
f.text(24, 22, "The window has a shape: cv2.getStructuringElement", 22, "bold")
f.text(24, 52, "1 means \"this cell counts\", 0 means \"ignore it\"", 14, "serif", QUIET)
for k, (name, note) in enumerate((("MORPH_RECT", "every cell counts"),
                                  ("MORPH_ELLIPSE", "a disc: kinder to round things"),
                                  ("MORPH_CROSS", "only the plus sign"))):
    K = cv2.getStructuringElement(getattr(cv2, name), (5, 5))
    x = 60 + k * 300
    f.grid(K, x + 30, 84, 30, lambda r, c, v: MARK if v else WHITE, lambda r, c, v: (str(v), WHITE if v else QUIET), px=13)
    f.text(x + 105, 250, "cv2." + name, 14, "monob", INK, anchor="ma")
    f.text(x + 105, 272, note, 14, "serif", QUIET, anchor="ma")
f.im.save(os.path.join(OUT, "kernels.png"), optimize=True)

# ---------------------------------------------------------------- B2 erode / dilate
G = np.zeros((10, 16), np.uint8)
G[2:8, 3:9] = 255          # a block
G[4:6, 5:7] = 0            # with a hole
G[3, 12] = 255             # a lone speck
G[6:8, 11:15] = 255        # a thin bar
CELL = 25

def morph_gif(op, name):
    is_erode = op == "erode"
    K = np.ones((3, 3), np.uint8)
    result = cv2.erode(G, K) if is_erode else cv2.dilate(G, K)
    pad = np.pad(G, 1, constant_values=255 if is_erode else 0)   # OpenCV's default border
    order = [(r, c) for r in range(G.shape[0]) for c in range(G.shape[1])]
    steps = list(range(0, len(order), 4)) + [len(order) - 1]
    frames = []
    for s in steps:
        r, c = order[s]
        f = Frame(W, H)
        title = ("cv2.erode: keep the DARKEST pixel under the window" if is_erode
                 else "cv2.dilate: keep the BRIGHTEST pixel under the window")
        f.text(24, 22, title, 22, "bold")
        f.text(24, 52, "cv2.%s(image, None)  --  None means the default 3 x 3 square" % op, 14, "mono", QUIET)
        ix, iy, ox = 24, 110, 560
        f.text(ix, iy - 24, "input", 14, "serif", QUIET)
        f.grid(G, ix, iy, CELL, lambda rr, cc, v: WHITE if v else INK, line=(70, 82, 90))
        f.rect(ix + (c - 1) * CELL, iy + (r - 1) * CELL, ix + (c + 2) * CELL, iy + (r + 2) * CELL, outline=FLAG, w=3)
        win = pad[r:r + 3, c:c + 3]
        mx = 440
        f.text(mx + 45, iy - 16, "under the window", 13, "serif", QUIET, anchor="ma")
        f.grid(win, mx, iy + 6, 30, lambda rr, cc, v: WHITE if v else INK, line=(70, 82, 90))
        val = win.min() if is_erode else win.max()
        f.text(mx + 45, iy + 116, ("min" if is_erode else "max") + " = " + ("white" if val else "black"),
               14, "monob", FLAG, anchor="ma")
        f.arrow(mx + 45, iy + 130, mx + 45, iy + 160, FLAG, 2)
        f.rect(mx + 30, iy + 164, mx + 60, iy + 194, fill=WHITE if val else INK, outline=FLAG, w=2.5)
        done = np.full(G.shape, -1, int)
        for rr, cc in order[:s + 1]:
            done[rr, cc] = result[rr, cc]
        f.text(ox, iy - 24, "output (filled in as the window moves)", 14, "serif", QUIET)
        f.grid(done, ox, iy, CELL, lambda rr, cc, v: FAINT if v < 0 else (WHITE if v else INK), line=(170, 180, 186))
        f.rect(ox + c * CELL, oy := iy + r * CELL, ox + (c + 1) * CELL, oy + CELL, outline=FLAG, w=3)
        if is_erode:
            msg = ["One black neighbour is enough to turn a pixel black,",
                   "so white shapes shrink, the lone speck vanishes, the hole grows."]
        else:
            msg = ["One white neighbour is enough to turn a pixel white,",
                   "so white shapes grow, the hole fills in, the speck swells."]
        f.text(24, 370, msg[0], 16, "serif", INK)
        f.text(24, 392, msg[1], 16, "serif", INK)
        frames.append(f)
    frames += [frames[-1]] * 8
    D.save_gif(frames, os.path.join(OUT, name), ms=150)

morph_gif("erode", "erode.gif")
morph_gif("dilate", "dilate.gif")

# ---------------------------------------------------------------- B3 iterations
qafza = cv2.imread(CH4 + "session 1/images/qafza.png", 0)
seq = [("the original", qafza)]
er = qafza
for n in (1, 2, 3):
    seq.append(("cv2.erode(..., iterations=%d)" % n, cv2.erode(qafza, None, iterations=n)))
eroded3 = seq[-1][1]
for n in (1, 2, 3):
    seq.append(("cv2.dilate(eroded, iterations=%d)" % n, cv2.dilate(eroded3, None, iterations=n)))
base = (qafza > 127).sum()
frames = []
for lab, im in seq:
    f = Frame(W, 330)
    f.text(24, 22, "Erode three times, then dilate three times", 22, "bold")
    f.text(24, 52, "the loop in 01_morphological.py", 14, "serif", QUIET)
    f.image(im, 24, 80, 912, 228)
    f.rect(24, 80, 400, 116, fill=(22, 36, 46))
    f.text(36, 98, lab, 15, "monob", WHITE, anchor="lm")
    f.text(936, 98, "white pixels: %d%% of the original" % round((im > 127).sum() / base * 100), 15, "mono", WHITE, anchor="rm")
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "iterations.gif"), ms=950)

# ---------------------------------------------------------------- B4 open / close
noise = cv2.imread(CH4 + "session 1/images/qafza_noise.png", 0)
y0, y1, x0, x1 = 30, 170, 40, 360
f = Frame(W, 470)
f.text(24, 22, "Opening removes specks; closing fills gaps", 22, "bold")
f.text(24, 52, "cv2.morphologyEx(noise, op, cv2.getStructuringElement(cv2.MORPH_RECT, size))", 14, "mono", QUIET)
clean = (qafza > 127).sum()
rows = [("MORPH_OPEN", "erode, then dilate"), ("MORPH_CLOSE", "dilate, then erode")]
for ri, (op, how) in enumerate(rows):
    y = 96 + ri * 186
    f.text(24, y + 40, op, 15, "monob", INK)
    f.text(24, y + 62, how, 14, "serif", QUIET)
    for ci, size in enumerate((None, 3, 5, 7)):
        x = 190 + ci * 190
        if size is None:
            im, lab = noise, "the noisy input"
        else:
            K = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
            im, lab = cv2.morphologyEx(noise, getattr(cv2, op), K), "%d x %d" % (size, size)
        f.image(im[y0:y1, x0:x1], x, y, 176, 77)
        f.text(x + 88, y + 96, lab, 13, "monob" if size else "serif", INK, anchor="ma")
        f.text(x + 88, y + 116, "%d white px" % (im > 127).sum(), 12, "mono", QUIET, anchor="ma")
f.text(24, 452, "The clean letters alone are %d white pixels. Opening heads back towards it; closing keeps every speck and grows." % clean,
       14, "serif", INK)
f.im.save(os.path.join(OUT, "open_close.png"), optimize=True)

# ---------------------------------------------------------------- B5 gradient + hats
car = cv2.imread(CH4 + "session 1/images/car.png", 0)
R = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
tophat = cv2.morphologyEx(car, cv2.MORPH_TOPHAT, R)
blackhat = cv2.morphologyEx(car, cv2.MORPH_BLACKHAT, R)
K3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
grad = cv2.morphologyEx(qafza, cv2.MORPH_GRADIENT, K3)
f = Frame(W, 500)
f.text(24, 22, "Three more: an outline, and what opening and closing leave behind", 22, "bold")
f.image(qafza[y0:y1, x0:x1], 24, 70, 300, 131)
f.image(grad[y0:y1, x0:x1], 344, 70, 300, 131)
f.text(174, 216, "the original", 13, "serif", QUIET, anchor="ma")
f.text(494, 216, "MORPH_GRADIENT = dilate - erode", 13, "monob", INK, anchor="ma")
f.text(664, 90, "Where the grown shape and the", 15, "serif", INK)
f.text(664, 112, "shrunk shape disagree is exactly", 15, "serif", INK)
f.text(664, 134, "the border, so what is left is", 15, "serif", INK)
f.text(664, 156, "an outline.", 15, "serif", INK)
cy0, cy1, cx0, cx1 = 120, 240, 150, 380
for k, (lab, im, note) in enumerate((("car.png, grayscale", car, "the original"),
                                     ("MORPH_TOPHAT, 13 x 5", tophat, "image - opening: small BRIGHT things"),
                                     ("MORPH_BLACKHAT, 13 x 5", blackhat, "closing - image: small DARK things"))):
    x = 24 + k * 312
    f.image(im[cy0:cy1, cx0:cx1], x, 252, 296, 154)
    f.text(x + 148, 424, lab, 13, "monob", INK, anchor="ma")
    f.text(x + 148, 444, note, 13, "serif", QUIET, anchor="ma")
f.text(24, 480, "Blackhat makes the dark letters of the number plate stand out, which is why plate readers use it.", 14, "serif", INK)
f.im.save(os.path.join(OUT, "gradient_hats.png"), optimize=True)

# ---------------------------------------------------------------- contact sheet
names = ["kernels.png", "erode.gif", "dilate.gif", "iterations.gif", "open_close.png", "gradient_hats.png"]
thumbs = []
for n in names:
    im = Image.open(os.path.join(OUT, n))
    picks = [0, im.n_frames // 2, im.n_frames - 1] if getattr(im, "n_frames", 1) > 1 else [0]
    for fr in picks:
        im.seek(fr); t = im.convert("RGB"); t.thumbnail((480, 250)); thumbs.append(t)
sheet = Image.new("RGB", (970, 260 * ((len(thumbs) + 1) // 2)), (200, 200, 200))
for k, t in enumerate(thumbs):
    sheet.paste(t, ((k % 2) * 485, (k // 2) * 260))
sheet.save(os.path.join(HERE, "_contact_morph.png"))
for n in names:
    im = Image.open(os.path.join(OUT, n))
    print("%-20s %4d frames  %6.0f KB" % (n, getattr(im, "n_frames", 1), os.path.getsize(os.path.join(OUT, n)) / 1024))
