"""Chapter 3 slides:  python3 build.py   (needs OpenCV, imutils, NumPy, Pillow)

The animations are made here by running the session scripts' own OpenCV calls on the
session images. puttext.png, fonts.png, bitwise.png and interp.jpg are kept as they were
drawn for the earlier chapter guide. The deck shell comes from ../../slides_kit.
"""
import math
import os
import subprocess
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(os.path.dirname(HERE))
CH3 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CV, "slides_kit"))

import numpy as np
import cv2
import imutils
import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, WHITE, MARK, FLAG, GREEN
import deck

OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)
W = 960
S1, S2, S3 = (os.path.join(CH3, "session %d" % n) for n in (1, 2, 3))


def bgr(c):
    return (c[2], c[1], c[0])


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def load(path):
    img = cv2.imread(path)
    assert img is not None, path
    return img


logo = load(os.path.join(S2, "images", "OpenCV_Logo.png"))
elon = load(os.path.join(S2, "images", "elon.jpg"))
nature = load(os.path.join(S3, "images", "nature.jpeg"))
LH, LW = logo.shape[:2]


def frame(title, h=440):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    return f


def lines_at(f, x, y, lines, px=15.5, gap=25, kind="serif", fill=INK):
    for k, line in enumerate(lines):
        f.text(x, y + k * gap, line, px, kind, fill)


# -------------------------------------------------------------- argparse.gif
def run(args):
    p = subprocess.run([sys.executable] + args, cwd=S1, capture_output=True, text=True, timeout=30)
    return [l for l in (p.stdout + p.stderr).splitlines() if l.strip()], p.returncode


ok_out, ok_code = run(["01_arg.py", "--number1", "10", "--number2", "34"])
bad_out, bad_code = run(["01_arg.py", "--number1", "10"])
assert ok_code == 0 and bad_code != 0, (ok_out, bad_out)
CMD1 = "$ python 01_arg.py --number1 10 --number2 34"
CMD2 = "$ python 01_arg.py --number1 10"
NOTE1 = ["--number1 10  becomes", "args[\"number1\"] = \"10\"", "", "Every value arrives as a string:",
         "\"10\" + \"34\" would give \"1034\",", "so the script calls int() first."]
NOTE2 = ["Leave out a required one and", "argparse stops before your code", "runs, and says what is missing."]


def term(done, typing=None, note=None):
    f = frame("argparse: values from the command line", 420)
    f.rect(24, 70, 624, 400, fill=(20, 28, 34), r=6)
    y = 94
    for kind, text in done:
        for piece in textwrap.wrap(text, 70) or [""]:
            f.text(40, y, piece, 13, "mono", (110, 200, 140) if kind == "cmd" else (220, 230, 235))
            y += 22
    if typing is not None:
        f.text(40, y, typing + "_", 13, "mono", (110, 200, 140))
    if note:
        lines_at(f, 650, 96, note)
    return f


frames = []
for n in range(0, len(CMD1) + 1, 5):
    frames.append(term([], CMD1[:n]))
done = [("cmd", CMD1)]
for line in ok_out:
    done.append(("out", line))
    frames.append(term(done))
frames += [term(done, note=NOTE1)] * 14
for n in range(0, len(CMD2) + 1, 5):
    frames.append(term(done, CMD2[:n], NOTE1))
done = done + [("cmd", CMD2)]
for line in bad_out:
    done.append(("out", line))
frames += [term(done, note=NOTE2)] * 16
D.save_gif(frames, os.path.join(OUT, "argparse.gif"), ms=140)

# ---------------------------------------------------------------- coords.gif
SC = 0.8
CPX, CPY, CPW, CPH = 48, 96, int(LW * SC), int(LH * SC)
pts = [(20, 20), (214, 60), (300, 200), (150, 300), (60, 340), (400, 360), (LW - 1, LH - 1), (300, 200)]
path = []
for p, q in zip(pts, pts[1:]):
    for t in np.linspace(0, 1, 5)[:-1]:
        path.append((int(round(p[0] + (q[0] - p[0]) * t)), int(round(p[1] + (q[1] - p[1]) * t))))
path.append(pts[-1])
frames = []
for (x, y) in path:
    f = frame("Where a pixel is: (0, 0) is the top-left corner", 456)
    f.image(logo, CPX, CPY, CPW, CPH)
    f.arrow(CPX, CPY - 16, CPX + CPW + 16, CPY - 16, INK, 1.4, 7)
    f.text(CPX + CPW + 22, CPY - 16, "x", 15, "bold", INK, anchor="lm")
    f.arrow(CPX - 16, CPY, CPX - 16, CPY + CPH + 16, INK, 1.4, 7)
    f.text(CPX - 16, CPY + CPH + 22, "y", 15, "bold", INK, anchor="ma")
    sx, sy = CPX + (x + .5) * SC, CPY + (y + .5) * SC
    f.line(CPX, sy, CPX + CPW, sy, FLAG, 1)
    f.line(sx, CPY, sx, CPY + CPH, FLAG, 1)
    f.dot(sx, sy, 4.5, FLAG)
    B, G, R = [int(v) for v in logo[y, x]]
    f.text(440, 100, "x = %d" % x, 22, "monob", INK)
    f.text(640, 100, "y = %d" % y, 22, "monob", INK)
    f.text(440, 150, "OpenCV draws with (x, y):", 15, "serif", QUIET)
    f.text(440, 176, "cv2.circle(image, (%d, %d), 5, ...)" % (x, y), 13.5, "mono", INK)
    f.text(440, 222, "NumPy reads with [y, x]:", 15, "serif", QUIET)
    f.text(440, 248, "image[%d, %d]  ->  [B, G, R]" % (y, x), 13.5, "mono", INK)
    f.text(440, 272, "= [%d, %d, %d]" % (B, G, R), 13.5, "monob", INK)
    f.rect(440, 300, 540, 360, fill=(R, G, B), outline=RULE, w=1)
    f.text(560, 318, "x counts columns from the left,", 14, "serif", INK)
    f.text(560, 340, "y counts rows from the top.", 14, "serif", INK)
    f.text(64, 426, "The last pixel of this %d x %d logo is (%d, %d): one less than the size." % (LW, LH, LW - 1, LH - 1), 15, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "coords.gif"), ms=260)

# --------------------------------------------------------------- slicing.gif
cX, cY = LW // 2, LH // 2


def tint(rect, colour, base=None):
    img = (logo if base is None else base).copy()
    x0, y0, x1, y1 = rect
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (0.55 * roi + 0.45 * np.array(bgr(colour))).astype(np.uint8)
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), bgr(colour), 3)
    return img


guides = logo.copy()
cv2.line(guides, (cX, 0), (cX, LH), bgr(FLAG), 2)
cv2.line(guides, (0, cY), (LW, cY), bgr(FLAG), 2)
SLICES = [(guides, None, "(h, w, d) = image.shape  ->  (%d, %d, 3)" % (LH, LW),
           ["cX, cY = w // 2, h // 2  ->  %d, %d" % (cX, cY), "cX is a column (an x);", "cY is a row (a y)."], INK),
          (tint((0, 0, cX, cY), MARK), logo[0:cY, 0:cX], "top_left = image[0:cY, 0:cX]", ["rows first, then columns"], MARK),
          (tint((cX, 0, LW, cY), MARK), logo[0:cY, cX:], "top_right = image[0:cY, cX:]", ["a blank after the colon", "means to the end"], MARK),
          (tint((0, cY, cX, LH), MARK), logo[cY:, 0:cX], "bottom_left = image[cY:, 0:cX]", [], MARK),
          (tint((cX, cY, LW, LH), MARK), logo[cY:, cX:], "bottom_right = image[cY:, cX:]", ["the four quarters tile", "the picture exactly"], MARK),
          (tint((50, 260, 375, 360), GREEN), logo[260:360, 50:375], "Open_cv = image[260:360, 50:375]", ["rows 260 to 360 (down),", "columns 50 to 375 (across)"], GREEN),
          (tint((0, 0, cY, cX), FLAG), logo[0:cX, 0:cY], "image[0:cX, 0:cY]   -- the swapped mistake", ["x and y in the wrong places:", "not a quarter at all"], FLAG)]
frames = []
for img, crop, code, notes, col in SLICES:
    f = frame("Cropping is slicing: image[y0:y1, x0:x1]")
    f.image(img, 24, 80, CPW, CPH)
    f.text(400, 96, code, 13.5, "monob", col)
    lines_at(f, 400, 132, notes)
    if crop is not None:
        h, w = crop.shape[:2]
        s = min(300 / w, 190 / h, 1.0)
        f.image(crop, 400, 216, w * s, h * s)
        f.text(400, 216 + h * s + 18, "%d rows x %d columns" % (h, w), 14, "monob", col)
    frames.append(f)
assert sum(q.shape[0] * q.shape[1] for q in (logo[0:cY, 0:cX], logo[0:cY, cX:], logo[cY:, 0:cX], logo[cY:, cX:])) == LH * LW
D.save_gif(frames, os.path.join(OUT, "slicing.gif"), ms=2300)

# ------------------------------------------------------------------ draw.gif
DS = 350 / 256
CALLS = [("cv2.rectangle(output, (165, 165), (225, 225), (0, 0, 255), 2)",
          lambda o: cv2.rectangle(o, (165, 165), (225, 225), (0, 0, 255), 2), [(165, 165), (225, 225)],
          ["(165, 165): the top-left corner", "(225, 225): the bottom-right corner", "(0, 0, 255) is RED: colours are BGR", "2: the line thickness; -1 fills it"]),
         ("cv2.circle(output, (30, 50), 10, (0, 0, 255), 1)",
          lambda o: cv2.circle(o, (30, 50), 10, (0, 0, 255), 1), [(30, 50)],
          ["(30, 50): the centre, x first", "10: the radius, in pixels", "1: a thin outline"]),
         ("cv2.line(output, (0, 0), (200, 200), (0, 255, 0), 3)",
          lambda o: cv2.line(o, (0, 0), (200, 200), (0, 255, 0), 3), [(0, 0), (200, 200)],
          ["from (0, 0), the top-left corner,", "to (200, 200)", "(0, 255, 0) is green, 3 px thick"]),
         ("cv2.putText(output, \"Hey Qafza, this is elon!\", (70, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)",
          lambda o: cv2.putText(o, "Hey Qafza, this is elon!", (70, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1), [(70, 120)],
          ["(70, 120): the BOTTOM-left of the text", "0.4: a small font scale", "(255, 255, 255): white"])]
frames = []
for code, fn, points, notes in CALLS:
    for drawn in (False, True):
        out = elon.copy()
        if drawn:
            fn(out)
        f = frame("Drawing: every point is (x, y)", 450)
        f.image(out, 24, 70, 350, 350, nearest=False)
        for (px, py) in points:
            sx, sy = 24 + px * DS, 70 + py * DS
            f.dot(sx, sy, 5, FLAG)
            f.text(sx + 8, sy - 8 if py > 20 else sy + 14, "(%d, %d)" % (px, py), 13, "monob", FLAG)
        lines_at(f, 400, 96, notes, 16, 30)
        for k, piece in enumerate(textwrap.wrap(code, 64)):
            f.text(400, 250 + k * 22, piece, 13, "mono", MARK)
        frames.append(f)
D.save_gif(frames, os.path.join(OUT, "draw.gif"), ms=1800)


# ------------------------------------------------------------------ flip.gif
def squash(img, sx, sy):
    h, w = img.shape[:2]
    out = np.full((h, w, 3), 247, np.uint8)
    im = img
    if sx < 0:
        im = cv2.flip(im, 1)
    if sy < 0:
        im = cv2.flip(im, 0)
    nw, nh = max(1, int(round(abs(sx) * w))), max(1, int(round(abs(sy) * h)))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = im
    return out


FLIPS = [(0, "flips around the x-axis:", ["top and bottom swap.", "The picture is upside down."]),
         (1, "flips around the y-axis:", ["left and right swap.", "The picture is mirrored."]),
         (-1, "both at once:", ["the same as turning it", "180 degrees."])]
assert np.array_equal(cv2.flip(logo, -1), cv2.rotate(logo, cv2.ROTATE_180))
frames = []
for code, head, notes in FLIPS:
    for s in list(np.linspace(1, -1, 9)) + [-1] * 5:
        sx = s if code in (1, -1) else 1
        sy = s if code in (0, -1) else 1
        img = squash(logo, sx, sy)
        if s == -1:
            assert np.array_equal(img, cv2.flip(logo, code))
        f = frame("cv2.flip: what 0, 1 and -1 mean", 420)
        f.image(logo, 24, 120, 250, 221)
        f.text(149, 356, "original", 14, "serif", QUIET, anchor="ma")
        f.image(img, 310, 90, 300, 265, border=RULE)
        f.text(460, 372, "cv2.flip(image, %d)" % code, 15, "monob", INK, anchor="ma")
        f.text(650, 110, "cv2.flip(image, %d)" % code, 18, "monob", MARK)
        f.text(650, 150, head, 17, "bold", INK)
        lines_at(f, 650, 182, notes, 16, 26)
        f.text(650, 300, "Any positive number acts like 1,", 14, "serif", QUIET)
        f.text(650, 322, "any negative like -1. Only 0 is", 14, "serif", QUIET)
        f.text(650, 344, "special.", 14, "serif", QUIET)
        frames.append(f)
D.save_gif(frames, os.path.join(OUT, "flip.gif"), ms=110)

# ---------------------------------------------------------------- rotate.gif
rb = imutils.rotate_bound(logo, 30)
H2, W2 = rb.shape[:2]
cy0, cx0 = (H2 - LH) // 2, (W2 - LW) // 2
centre = cv2.cvtColor(rb[cy0:cy0 + LH, cx0:cx0 + LW], cv2.COLOR_BGR2GRAY).astype(int)
d_cw = np.abs(centre - cv2.cvtColor(imutils.rotate(logo, -30), cv2.COLOR_BGR2GRAY).astype(int)).mean()
d_ccw = np.abs(centre - cv2.cvtColor(imutils.rotate(logo, 30), cv2.COLOR_BGR2GRAY).astype(int)).mean()
BOUND_CW = d_cw < d_ccw
print("rotate_bound(30) matches rotate(-30)? %s  (%.1f vs %.1f)" % (BOUND_CW, d_cw, d_ccw))
SCALE = 296 / np.hypot(LW, LH)
frames = []
for ang in range(0, 361, 15):
    f = frame("Turning: imutils.rotate keeps the frame, rotate_bound grows it", 440)
    for k, (img, title, sub) in enumerate(((imutils.rotate(logo, ang), "imutils.rotate(image, %d)" % ang, "frame stays %d x %d: corners cut" % (LW, LH)),
                                          (imutils.rotate_bound(logo, ang), "imutils.rotate_bound(image, %d)" % ang, None))):
        bx = 24 + k * 470
        f.rect(bx, 70, bx + 440, 380, fill=(236, 240, 242))
        h, w = img.shape[:2]
        f.image(img, bx + 220 - w * SCALE / 2, 225 - h * SCALE / 2, w * SCALE, h * SCALE, border=MARK)
        f.text(bx, 400, title, 14, "monob", INK)
        f.text(bx, 424, sub or "canvas grows to %d x %d: nothing cut" % (w, h), 13.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "rotate.gif"), ms=170)

# ------------------------------------------------------------- translate.gif
route = [(0, 0), (100, 0), (100, 60), (-80, 60), (-80, -40), (0, 0)]
frames = []
for p, q in zip(route, route[1:]):
    for t in np.linspace(0, 1, 6)[:-1]:
        tx, ty = int(round(p[0] + (q[0] - p[0]) * t)), int(round(p[1] + (q[1] - p[1]) * t))
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        moved = cv2.warpAffine(logo, M, (LW, LH))
        assert np.array_equal(moved, imutils.translate(logo, tx, ty))
        f = frame("Moving: tx across, ty down", 440)
        f.image(moved, 24, 80, CPW, CPH, border=MARK)
        f.text(400, 100, "tx = %d     ty = %d" % (tx, ty), 22, "monob", INK)
        f.text(400, 150, "M = np.float32([[1, 0, %d], [0, 1, %d]])" % (tx, ty), 13.5, "mono", INK)
        f.text(400, 176, "cv2.warpAffine(image, M, (w, h))", 13.5, "mono", INK)
        f.text(400, 202, "the same as imutils.translate(image, %d, %d)" % (tx, ty), 13.5, "mono", QUIET)
        lines_at(f, 400, 250, ["tx > 0 moves right, tx < 0 moves left.", "ty > 0 moves down, ty < 0 moves up.", "",
                               "Where the picture leaves, OpenCV fills", "the gap with black."])
        frames.append(f)
frames += [frames[-1]] * 4
D.save_gif(frames, os.path.join(OUT, "translate.gif"), ms=150)

# ---------------------------------------------------------------- resize.png
squashed = cv2.resize(logo, (200, 200))
kept = imutils.resize(logo, width=200)
r = 200 / LW
assert kept.shape[:2] == (int(LH * r), 200)
f = frame("Resizing: a fixed size squashes, a ratio does not", 420)
s = 0.8
f.image(logo, 24, 80, LW * s, LH * s)
f.text(24 + LW * s / 2, 80 + LH * s + 16, "original: %d x %d" % (LW, LH), 14, "monob", INK, anchor="ma")
f.image(squashed, 420, 80, 200 * s, 200 * s, border=FLAG)
f.text(420 + 100 * s, 80 + 200 * s + 16, "cv2.resize(image, (200, 200))", 12.5, "mono", FLAG, anchor="ma")
f.text(420 + 100 * s, 80 + 200 * s + 36, "squashed: the ratio changed", 13.5, "serif", QUIET, anchor="ma")
f.image(kept, 700, 80, kept.shape[1] * s, kept.shape[0] * s, border=GREEN)
f.text(700 + 100 * s, 80 + kept.shape[0] * s + 16, "imutils.resize(image, width=200)", 12.5, "mono", GREEN, anchor="ma")
f.text(700 + 100 * s, 80 + kept.shape[0] * s + 36, "%d x %d: the ratio kept" % (kept.shape[1], kept.shape[0]), 13.5, "serif", QUIET, anchor="ma")
f.text(420, 330, "By hand, as 06_resizing.py does it:", 15, "bold", INK)
f.text(420, 356, "r = 200 / %d = %.3f" % (LW, r), 14, "mono", INK)
f.text(420, 380, "new height = int(%d * %.3f) = %d" % (LH, r, int(LH * r)), 14, "mono", INK)
f.im.save(os.path.join(OUT, "resize.png"), optimize=True)

# ------------------------------------------------------------ arithmetic.gif
small = cv2.resize(nature, (420, 315), interpolation=cv2.INTER_AREA)
add_cv = int(cv2.add(np.uint8([[200]]), np.uint8([[100]])).ravel()[0])
sub_cv = int(cv2.subtract(np.uint8([[50]]), np.uint8([[100]])).ravel()[0])
with np.errstate(over="ignore"):
    add_np = int(np.add(np.uint8(200), np.uint8(100)))
    sub_np = int(np.subtract(np.uint8([50]), np.uint8([100]))[0])
# a 1-D array this small is read as a plain number, so nothing saturates
add_1d = float(cv2.add(np.uint8([200]), np.uint8([100])).ravel()[0])
assert (add_cv, add_np, sub_cv, sub_np) == (255, 44, 0, 206), (add_cv, add_np, sub_cv, sub_np)
frames = []
for v in list(range(0, 151, 15)) + list(range(150, -1, -30)):
    f = frame("Brightening: cv2.add stops at 255, NumPy wraps around", 450)
    lighter = cv2.add(small, np.full(small.shape, v, np.uint8))
    wrapped = ((small.astype(np.uint16) + v) % 256).astype(np.uint8)
    f.image(lighter, 24, 70, 420, 315)
    f.image(wrapped, 492, 70, 420, 315)
    f.text(234, 400, "cv2.add(image, %d)" % v, 14, "monob", GREEN, anchor="ma")
    f.text(702, 400, "image + %d  (NumPy uint8)" % v, 14, "monob", FLAG, anchor="ma")
    f.text(24, 432, "a pixel of 200:   cv2.add -> %d    NumPy -> %d" % (min(255, 200 + v), (200 + v) % 256), 15, "mono", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "arithmetic.gif"), ms=320)

# ------------------------------------------------------------------ mask.gif
route = [(128, 100), (80, 150), (175, 160), (128, 100)]
frames = []
for p, q in zip(route, route[1:]):
    for t in np.linspace(0, 1, 6)[:-1]:
        cx, cy = int(p[0] + (q[0] - p[0]) * t), int(p[1] + (q[1] - p[1]) * t)
        mask = np.zeros(elon.shape[:2], np.uint8)
        cv2.circle(mask, (cx, cy), 60, 255, -1)
        kept = cv2.bitwise_and(elon, elon, mask=mask)
        f = frame("A mask keeps the pixels you circled", 380)
        for k, (img, cap) in enumerate(((elon, "elon"), (mask, "cv2.circle(mask, (%d, %d), 60, 255, -1)" % (cx, cy)),
                                        (kept, "bitwise_and(elon, elon, mask=mask)"))):
            x = 24 + k * 312
            f.image(img, x, 70, 270, 270)
            f.text(x, 356, cap, 11.5, "mono", INK)
        frames.append(f)
D.save_gif(frames, os.path.join(OUT, "mask.gif"), ms=150)

# --------------------------------------------------------------- interp.gif
# the same low-resolution patch blown up by each flag, as the zoom factor grows
REGION = nature[880:1160, 760:1040]               # water over rock: bright, hard edges
FLAGS = [("NEAREST", cv2.INTER_NEAREST), ("LINEAR", cv2.INTER_LINEAR),
         ("AREA", cv2.INTER_AREA), ("CUBIC", cv2.INTER_CUBIC),
         ("LANCZOS4", cv2.INTER_LANCZOS4)]
frames = []
for src in (48, 36, 28, 20, 14, 10, 7, 5):
    low = cv2.resize(REGION, (src, src), interpolation=cv2.INTER_AREA)
    f = frame("Enlarging invents pixels: what each flag invents", 392)
    f.text(24, 54, "%d x %d pixels blown up to 200 x 200 \u2014 about %dx" % (src, src, round(200 / src)),
           15.5, "serif", QUIET)
    f.image(low, 24, 86, 120, 120, nearest=True)
    f.text(24, 216, "the source, shown", 12, "mono", QUIET)
    f.text(24, 234, "pixel for pixel", 12, "mono", QUIET)
    for k, (name, flag) in enumerate(FLAGS):
        x = 176 + k * 156
        f.image(cv2.resize(low, (200, 200), interpolation=flag), x, 86, 142, 142)
        f.text(x, 244, "cv2.INTER_" + name, 12, "monob", MARK)
    f.text(24, 288, "nearest copies the closest pixel, so the squares stay square. The rest average neighbours:", 15.5, "serif", INK)
    f.text(24, 314, "linear over 2 x 2, cubic over 4 x 4, lanczos4 over 8 x 8 \u2014 smoother, and slower in that order.", 15.5, "serif", INK)
    same = np.array_equal(cv2.resize(low, (200, 200), interpolation=cv2.INTER_AREA),
                          cv2.resize(low, (200, 200), interpolation=cv2.INTER_NEAREST))
    f.text(24, 348, "area is really a shrinking filter. Enlarging, it stays blocky: %s"
           % ("identical to nearest at this whole-number zoom." if same else "close to nearest, %.2fx being uneven." % (200 / src)),
           15.5, "serif", QUIET)
    frames.append(f)
assert np.array_equal(cv2.resize(cv2.resize(REGION, (5, 5), interpolation=cv2.INTER_AREA), (200, 200), interpolation=cv2.INTER_AREA),
                      cv2.resize(cv2.resize(REGION, (5, 5), interpolation=cv2.INTER_AREA), (200, 200), interpolation=cv2.INTER_NEAREST)), \
    "INTER_AREA should equal INTER_NEAREST at a whole-number zoom"
D.save_gif(frames, os.path.join(OUT, "interp.gif"), ms=1100, hold_last=2400)

# --------------------------------------------------------- rotate_matrix.gif
# What imutils.rotate actually calls: a 2 x 3 matrix, then warpAffine. Every number
# in the matrix below comes from cv2.getRotationMatrix2D, and the check further down
# proves this pair is exactly what imutils runs for you.
import time

RH, RW = logo.shape[:2]
RCENTRE = (RW // 2, RH // 2)


def lost_fraction(M, w, h):
    """How much of the picture the warp throws off the edge of the frame."""
    kept = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (w, h))
    return 1.0 - float((kept > 0).mean())


frames = []
for angle, scale in [(a, 1.0) for a in (0, 15, 30, 45, 60, 75, 90)] + [(45, 0.6), (45, 1.4)]:
    M = cv2.getRotationMatrix2D(RCENTRE, angle, scale)
    turned = cv2.warpAffine(logo, M, (RW, RH))
    f = frame("cv2.getRotationMatrix2D, then cv2.warpAffine", 496)
    f.text(24, 54, "M = cv2.getRotationMatrix2D(center=%s, angle=%d, scale=%.1f)" % (RCENTRE, angle, scale),
           14, "mono", QUIET)
    f.text(24, 74, "rotated = cv2.warpAffine(image, M, (w, h))", 14, "mono", QUIET)

    f.image(logo, 24, 104, 240, 212)
    f.dot(24 + 120, 104 + 106, 4, FLAG)
    f.text(24, 330, "the input, %d x %d" % (RW, RH), 12.5, "mono", QUIET)
    f.text(24, 350, "the orange dot is the centre", 12.5, "mono", QUIET)

    f.text(300, 100, "the 2 x 3 matrix it returns", 13, "monob", MARK)
    f.grid(M, 300, 122, 88, colour_of=lambda r, c, v: blend(WHITE, MARK if v >= 0 else FLAG, min(abs(v) / 2.2, .5)),
           text_of=lambda r, c, v: ("%.2f" % v, INK), px=13)
    f.text(300, 306, "a = scale x cos(angle) = %.2f" % (scale * math.cos(math.radians(angle))), 12.5, "mono", INK)
    f.text(300, 326, "b = scale x sin(angle) = %.2f" % (scale * math.sin(math.radians(angle))), 12.5, "mono", INK)
    f.text(300, 352, "the third column is the shift that keeps", 12.5, "mono", QUIET)
    f.text(300, 370, "the centre where it was", 12.5, "mono", QUIET)

    f.image(turned, 620, 104, 240, 212)
    f.text(620, 330, "warpAffine, same %d x %d frame" % (RW, RH), 12.5, "mono", QUIET)
    f.text(620, 350, "%.0f%% of the picture is off the edge" % (100 * lost_fraction(M, RW, RH)),
           12.5, "monob", FLAG if lost_fraction(M, RW, RH) > 0.001 else GREEN)

    f.text(24, 404, "Positive angles turn counter-clockwise. scale is free: %.1f here, so the picture comes out %s."
           % (scale, "the same size" if scale == 1 else ("smaller" if scale < 1 else "larger")), 15.5, "serif", INK)
    f.text(24, 430, "The frame never changes, so anything pushed outside it is gone - that is where the cut corners "
           "come from.", 15.5, "serif", INK)
    f.text(24, 456, "imutils.rotate(image, angle) is these two calls; imutils.rotate_bound adds the two numbers that "
           "grow the canvas.", 15.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "rotate_matrix.gif"), ms=900, hold_last=2600)

# the claim on that slide, checked: imutils really is this pair
M45 = cv2.getRotationMatrix2D(RCENTRE, 45, 1.0)
assert np.array_equal(cv2.warpAffine(logo, M45, (RW, RH)), imutils.rotate(logo, 45)), \
    "imutils.rotate is no longer getRotationMatrix2D + warpAffine"

# ----------------------------------------------------------- rotate_fast.png
# The quarter turns have their own call: no matrix, no interpolation, no loss.
QUARTERS = [("cv2.ROTATE_90_CLOCKWISE", cv2.ROTATE_90_CLOCKWISE, -90),
            ("cv2.ROTATE_180", cv2.ROTATE_180, 180),
            ("cv2.ROTATE_90_COUNTERCLOCKWISE", cv2.ROTATE_90_COUNTERCLOCKWISE, 90)]
f = frame("cv2.rotate: the quarter turns, without a matrix", 512)
f.text(24, 54, "cv2.rotate(image, flag)  --  90, 180 and 270 degrees only, and nothing is thrown away",
       15.5, "serif", QUIET)
f.image(logo, 24, 92, 200, 176)
f.text(24, 282, "the input", 12.5, "mono", QUIET)
f.text(24, 302, "%d x %d" % (RW, RH), 12.5, "monob", INK)
for k, (name, flag, angle) in enumerate(QUARTERS):
    turned = cv2.rotate(logo, flag)
    th, tw = turned.shape[:2]
    x = 258 + k * 236
    box_h = 176 if tw >= th else 200
    box_w = int(box_h * tw / th)
    f.image(turned, x, 92, min(box_w, 210), box_h if box_w <= 210 else int(210 * th / tw))
    f.text(x, 282, name.replace("cv2.", ""), 12, "monob", MARK)
    f.text(x, 302, "%d x %d" % (tw, th), 12.5, "monob", INK if (tw, th) == (RW, RH) else FLAG)

# measured, on this machine: the quarter turn against the general warp
M90 = cv2.getRotationMatrix2D(RCENTRE, 90, 1.0)
t0 = time.perf_counter()
for _ in range(300):
    cv2.rotate(logo, cv2.ROTATE_90_COUNTERCLOCKWISE)
t_rot = (time.perf_counter() - t0) / 300 * 1e6
t0 = time.perf_counter()
for _ in range(300):
    cv2.warpAffine(logo, M90, (RW, RH))
t_warp = (time.perf_counter() - t0) / 300 * 1e6
square = logo[:min(RW, RH), :min(RW, RH)]
SQ = square.shape[0]
ref90 = cv2.rotate(square, cv2.ROTATE_90_COUNTERCLOCKWISE)
exact = cv2.warpAffine(square, cv2.getRotationMatrix2D(((SQ - 1) / 2.0, (SQ - 1) / 2.0), 90, 1.0), (SQ, SQ))
rounded = cv2.warpAffine(square, cv2.getRotationMatrix2D((SQ // 2, SQ // 2), 90, 1.0), (SQ, SQ))
same = np.array_equal(exact, ref90)
off_by = float(np.abs(rounded.astype(int) - ref90.astype(int)).mean())
f.text(24, 350, "A quarter turn moves whole pixels, so there is nothing to interpolate and nothing to lose. "
       "cv2.rotate also", 15.5, "serif", INK)
f.text(24, 376, "swaps the sides for 90 and 270: %d x %d becomes %d x %d, which warpAffine on a fixed frame cannot do."
       % (RW, RH, RH, RW), 15.5, "serif", INK)
f.text(24, 404, "On a square crop the two agree pixel for pixel - but only with the exact centre, ((w-1)/2, (h-1)/2). "
       "Pass w//2 and you", 15.5, "serif", QUIET)
f.text(24, 428, "are half a pixel out: %.1f grey levels of difference here, from a rotation that should be exact. "
       "The quarter turn also costs" % off_by, 15.5, "serif", QUIET)
f.text(24, 452, "%.0f us against %.0f us for the general warp." % (t_rot, t_warp), 15.5, "serif", QUIET)
f.text(24, 482, "Exact quarter turn: cv2.rotate. Any other angle: getRotationMatrix2D and warpAffine.",
       16, "bold", INK)
D.save_png(f, os.path.join(OUT, "rotate_fast.png"))
assert same, "cv2.rotate and warpAffine no longer agree on a square"
print("rotate: imutils.rotate == warpAffine(getRotationMatrix2D) | quarter turn %.0f us vs warp %.0f us" % (t_rot, t_warp))

# ------------------------------------------------------------ interp_how.gif
import interp_how

interp_how.check()                      # the arithmetic on the slide, against cv2
interp_how.gif(OUT)

# ----------------------------------------------------------- bitwise_uses.png
# one practical use per operation, on a real picture and two real masks
pct = lambda a: round((a > 0).mean() * 100)
h_, w_ = nature.shape[:2]
side = min(h_, w_)
photo = cv2.resize(nature[(h_ - side) // 2:(h_ + side) // 2, (w_ - side) // 2:(w_ + side) // 2],
                   (256, 256), interpolation=cv2.INTER_AREA)
a_mask = np.zeros((256, 256), np.uint8)
cv2.circle(a_mask, (110, 96), 74, 255, -1)
b_mask = np.zeros((256, 256), np.uint8)
cv2.rectangle(b_mask, (60, 140), (240, 236), 255, -1)

uses = [("mask=a", a_mask, "and", "keep what the circle covers"),
        ("mask=cv2.bitwise_or(a, b)", cv2.bitwise_or(a_mask, b_mask), "or", "join two masks, keep either"),
        ("mask=cv2.bitwise_xor(a, b)", cv2.bitwise_xor(a_mask, b_mask), "xor", "keep the rest, drop the overlap"),
        ("mask=cv2.bitwise_not(a)", cv2.bitwise_not(a_mask), "not", "flip it: keep the background")]

f = frame("One use for each, on a real picture", 618)
f.text(24, 52, "Every panel below is cv2.bitwise_and(img, img, mask=m): it keeps img where m is white.", 15.5, "serif", QUIET)
for k, (img, cap) in enumerate(((photo, "the picture"), (a_mask, "mask a: a circle"), (b_mask, "mask b: a rectangle"))):
    x = 24 + k * 176
    f.image(img, x, 84, 150, 150)
    f.text(x, 244, cap, 12, "mono", QUIET)
f.line(24, 286, 936, 286)
for k, (call, m, name, why) in enumerate(uses):
    x = 24 + k * 240
    f.image(cv2.bitwise_and(photo, photo, mask=m), x, 310, 200, 200)
    f.text(x, 524, call, 13, "monob", MARK)
    f.text(x, 552, name, 18, "bold", INK)
    f.text(x + 200, 556, "%d%%" % pct(m), 13, "mono", QUIET, anchor="ra")
    f.text(x, 578, why, 15, "serif", QUIET)
D.save_png(f, os.path.join(OUT, "bitwise_uses.png"))

# ----------------------------------------------------------------- split.gif
B_, G_, R_ = cv2.split(logo)
zero = np.zeros_like(B_)
SW, SH, SX = 288, 254, [24, 336, 648]


def split_frame(xs, imgs, labels, note):
    f = frame("cv2.split and cv2.merge", 420)
    for x, im, lab in zip(xs, imgs, labels):
        f.image(im, x, 76, SW, SH)
        if lab:
            f.text(x + SW / 2, 346, lab, 15, "monob", INK, anchor="ma")
    f.text(24, 390, note, 16, "serif", INK)
    return f


frames = [split_frame([336], [logo], ["image"], "The logo: three coloured rings.")] * 4
for t in np.linspace(0, 1, 7):
    frames.append(split_frame([336 + (s - 336) * t for s in SX], [R_, G_, B_], ["Red", "Green", "Blue"] if t == 1 else [None] * 3,
                              "(B, G, R) = cv2.split(image)"))
frames += [split_frame(SX, [R_, G_, B_], ["Red", "Green", "Blue"], "Each channel is grayscale: its own ring is bright, the white background is bright in all three.")] * 7
tinted = [cv2.merge([zero, zero, R_]), cv2.merge([zero, G_, zero]), cv2.merge([B_, zero, zero])]
frames += [split_frame(SX, tinted, ["merge([zeros, zeros, R])", "merge([zeros, G, zeros])", "merge([B, zeros, zeros])"],
                       "Merged with two channels of zeros, each one shows in its own colour.")] * 7
for t in np.linspace(0, 1, 7):
    frames.append(split_frame([s + (336 - s) * t for s in SX], tinted, [None] * 3, "cv2.merge([B, G, R])"))
merged = cv2.merge([B_, G_, R_])
assert np.array_equal(merged, logo)
frames += [split_frame([336], [merged], ["cv2.merge([B, G, R])"], "Merged back in B, G, R order: exactly the original.")] * 6
D.save_gif(frames, os.path.join(OUT, "split.gif"), ms=160)

# ----------------------------------------------------------------------- deck
rect = np.zeros((300, 300), np.uint8)
cv2.rectangle(rect, (25, 25), (275, 275), 255, -1)
circ = np.zeros((300, 300), np.uint8)
cv2.circle(circ, (150, 150), 150, 255, -1)
rotate_bound_row = ("imutils.rotate_bound(img, 45)",
                    "45&deg; <b>%s</b> &mdash; the opposite way to imutils.rotate &mdash; and the canvas grows so nothing is cut"
                    % ("clockwise" if BOUND_CW else "counter-clockwise"))
slides = [
    deck.title("Qafza advanced course, Computer Vision chapter 3", "The OpenCV Toolbox",
               "Reading values, finding pixels, drawing, moving, resizing and masking &mdash; every call shown doing its work."),
    deck.toc("Five parts, three sessions", [(1, "The command line.", "argparse, session 1."),
                                            (2, "Pixels and where they are.", "Coordinates and slicing."),
                                            (3, "Drawing and text.", "Shapes, and putText."),
                                            (4, "Moving pictures.", "Flip, translate, rotate, resize."),
                                            (5, "Arithmetic and masks.", "add, bitwise, split and merge.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.pic(1, "argparse.gif", "Every course script takes its image path this way. <b>argparse</b> turns <code>--number1 10</code> into <code>args[\"number1\"]</code>."),
    deck.table(1, "What each part of add_argument means", ("you write", "what it does"),
               [("\"-n1\", \"--number1\"", "a short and a long name for the same value"),
                ("required=True", "stop with an error if it is missing"),
                ("help=\"number 1\"", "the text shown by <code>python 01_arg.py -h</code>"),
                ("type=float", "check and convert it for you &mdash; without it every value is a <b>string</b>"),
                ("vars(ap.parse_args())", "a dictionary: <code>args[\"number1\"]</code>")]),
    deck.pic(2, "coords.gif", "(0, 0) is the <b>top-left</b>. OpenCV drawing takes <b>(x, y)</b>; NumPy reading takes <b>[y, x]</b> &mdash; the same pixel, written both ways."),
    deck.pic(2, "slicing.gif", "A crop is a slice, rows first: <code>image[y0:y1, x0:x1]</code>. Swap x and y and you still get a picture &mdash; just the wrong one."),
    deck.pic(3, "draw.gif", "The four calls in <code>03_draw.py</code>, one at a time. Every point is <b>(x, y)</b>, every colour is <b>B, G, R</b>."),
    deck.table(3, "Drawing calls", ("you write", "what the numbers mean"),
               [("cv2.rectangle(img, pt1, pt2, color, thickness)", "two opposite corners, both (x, y)"),
                ("cv2.circle(img, center, radius, color, thickness)", "the centre (x, y) and a radius in pixels"),
                ("cv2.line(img, pt1, pt2, color, thickness)", "where it starts and where it ends"),
                ("thickness=-1", "fill the shape instead of outlining it"),
                ("color=(255, 0, 0)", "<b>blue</b> &mdash; OpenCV colours are B, G, R")]),
    deck.pic(3, "puttext.png", "<code>putText</code> anchors the text at its <b>bottom-left</b> corner, so <code>y = 0</code> puts it off the top of the image."),
    deck.pic(3, "fonts.png", "The eight built-in fonts, and what <code>fontScale</code>, <code>thickness</code> and <code>LINE_AA</code> change. No Arabic: those letters come out as <code>?</code>."),
    deck.pic(4, "flip.gif", "The number in <code>cv2.flip</code> names the <b>axis</b> the picture turns over. Around the x-axis, it goes upside down."),
    deck.pic(4, "translate.gif", "Moving is a matrix: <code>tx</code> across and <code>ty</code> down. Wherever the picture moves away from, OpenCV paints black."),
    deck.pic(4, "rotate.gif", "<code>imutils.rotate</code> keeps the frame and cuts the corners; <code>rotate_bound</code> grows the canvas so nothing is lost."),
    deck.pic(4, "rotate_matrix.gif", "What <code>imutils</code> is calling for you: <code>cv2.getRotationMatrix2D</code> builds a 2 &times; 3 matrix, <code>cv2.warpAffine</code> applies it. The third column is the shift that keeps the centre still."),
    deck.pic(4, "rotate_fast.png", "For an exact quarter turn there is a shorter road: <code>cv2.rotate</code> moves whole pixels, swaps the sides, loses nothing and is about five times quicker."),
    deck.table(4, "Which way is positive", ("you write", "what happens"),
               [("imutils.translate(img, 0, 100)", "x first, then y: <b>100 pixels down</b>"),
                ("imutils.translate(img, -50, 0)", "negative x moves it <b>left</b>"),
                ("imutils.rotate(img, 45)", "45&deg; <b>counter-clockwise</b> around the centre, same frame"),
                rotate_bound_row,
                ("cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)", "exact quarter turns only; also ROTATE_180 and ROTATE_90_COUNTERCLOCKWISE")]),
    deck.pic(4, "resize.png", "A fixed <code>(width, height)</code> squashes the picture. Give one side and work out the other from the ratio."),
    deck.pic(4, "interp_how.gif", "The arithmetic itself: which neighbours each flag reads, with what weight, and the number that comes out &mdash; checked against <code>cv2.resize</code>."),
    deck.table(4, "Interpolation flags", ("you write", "how it makes a new pixel"),
               [("cv2.INTER_NEAREST", "copies the closest pixel &mdash; fastest, blocky; use it on masks"),
                ("cv2.INTER_LINEAR", "blends the 2 &times; 2 neighbours &mdash; the default"),
                ("cv2.INTER_AREA", "averages an area &mdash; the right choice when <b>shrinking</b>"),
                ("cv2.INTER_CUBIC", "blends 4 &times; 4 &mdash; smoother when <b>enlarging</b>"),
                ("cv2.INTER_LANCZOS4", "blends 8 &times; 8 &mdash; slowest and sharpest")]),
    deck.pic(4, "interp.gif", "And what that does to a picture: the same patch blown up by each flag, as the zoom grows."),
    deck.pic(5, "arithmetic.gif", "OpenCV <b>saturates</b>: past 255 it stays at 255. NumPy on uint8 <b>wraps around</b> to 0 and starts again."),
    deck.table(5, "The same sums, two answers", ("you write", "gives"),
               [("cv2.add(np.uint8([[200]]), np.uint8([[100]]))", "<b>%d</b> &mdash; stops at the top" % add_cv),
                ("np.uint8(200) + np.uint8(100)", "<b>%d</b> &mdash; 300 wraps round to 300 &minus; 256" % add_np),
                ("cv2.subtract(np.uint8([[50]]), np.uint8([[100]]))", "<b>%d</b> &mdash; stops at the bottom" % sub_cv),
                ("np.subtract(np.uint8([50]), np.uint8([100]))", "<b>%d</b> &mdash; &minus;50 wraps round to 206" % sub_np),
                ("cv2.add(np.uint8([200]), np.uint8([100]))", "<b>%g</b> in OpenCV %s &mdash; a <b>1-D</b> array this small is read as a plain number, so it does not saturate. Use <b>[[200]]</b>, or a real image" % (add_1d, cv2.__version__))]),
    deck.pic(5, "bitwise.png", "The four bitwise calls decide one pixel at a time, on two black-and-white shapes."),
    deck.table(5, "and, or, xor, not", ("you write", "white where", "what you use it for"),
               [("cv2.bitwise_and(a, b)", "<b>both</b> are white &mdash; %d%% of this frame" % pct(cv2.bitwise_and(rect, circ)),
                 "keep the picture under one mask"),
                ("cv2.bitwise_or(a, b)", "<b>either</b> is white &mdash; %d%%" % pct(cv2.bitwise_or(rect, circ)),
                 "join two masks into one area"),
                ("cv2.bitwise_xor(a, b)", "<b>exactly one</b> is white &mdash; %d%%" % pct(cv2.bitwise_xor(rect, circ)),
                 "find where two masks disagree"),
                ("cv2.bitwise_not(a)", "a is <b>black</b>: every pixel flipped &mdash; %d%%" % pct(cv2.bitwise_not(circ)),
                 "invert a mask: keep the background instead"),
                ("cv2.bitwise_and(img, img, mask=m)", "keep the picture where the mask is white",
                 "the mask form of the same call")]),
    deck.pic(5, "bitwise_uses.png", "The same four calls on a photograph: <code>and</code> keeps one mask, <code>or</code> joins two, <code>xor</code> drops their overlap, <code>not</code> turns a mask inside out."),
    deck.pic(5, "mask.gif", "A mask is a black picture with a white shape. <code>bitwise_and</code> with <code>mask=</code> keeps only what is under the white."),
    deck.pic(5, "split.gif", "<code>cv2.split</code> gives three grayscale channels; <code>cv2.merge</code> puts them back, in B, G, R order."),
]
deck.build(os.path.join(HERE, "chapter_3.html"), "Chapter 3, The OpenCV Toolbox", slides, parts=5)
