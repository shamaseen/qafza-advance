"""Chapter 2 slides:  python3 build.py   (needs OpenCV, NumPy, Pillow)

Every picture in images/ is made here from the course photos. The deck shell -- keys,
part jumps and the whiteboard -- comes from ../../slides_kit.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(CV, "slides_kit"))

import numpy as np
import cv2
import draw as D
from draw import Frame, INK, QUIET, RULE, WHITE, MARK, FLAG, GREEN
import deck

OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)
W = 960


def bgr(c):
    return (c[2], c[1], c[0])


def load(*parts):
    img = cv2.imread(os.path.join(CV, *parts))
    assert img is not None, parts
    return img


nature = load("Chapter 4", "session 1", "images", "nature.jpg")
logo = load("Chapter 3", "session 2", "images", "OpenCV_Logo.png")
IH, IW = nature.shape[:2]
gray = cv2.cvtColor(nature, cv2.COLOR_BGR2GRAY)
PX, PY, PW, PH = 24, 74, 520, 345
RX = 578


def frame(title, h=440):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    return f


def side(f, head, lines, y=96):
    f.text(RX, y, head, 19, "bold", INK)
    for k, line in enumerate(lines):
        f.text(RX, y + 38 + k * 25, line, 15.5, "serif", INK)


# ------------------------------------------------------------------ zoom.gif
g = gray.astype(np.float32)
mu = cv2.blur(g, (12, 8))
var = cv2.blur(g * g, (12, 8)) - mu * mu
var[:30], var[-30:], var[:, :30], var[:, -30:] = 0, 0, 0, 0
ty, tx = np.unravel_index(int(var.argmax()), var.shape)
TITLE = "Zoom in far enough, and a picture is a table of numbers"
frames = []
f = frame(TITLE)
f.image(nature, PX, PY, PW, PH)
side(f, "A photo.", ["image = cv2.imread(\"nature.jpg\")", "", "image.shape is (%d, %d, 3):" % (IH, IW),
                     "%d rows, %d columns, 3 colours." % (IH, IW)])
frames += [f] * 4
STEPS = 10
for t in range(1, STEPS + 1):
    cw = int(round(IW * (12 / IW) ** (t / STEPS)))
    ch = int(round(cw * PH / PW))
    x0 = int(np.clip(tx - cw // 2, 0, IW - cw))
    y0 = int(np.clip(ty - ch // 2, 0, IH - ch))
    f = frame(TITLE)
    f.image(nature[y0:y0 + ch, x0:x0 + cw], PX, PY, PW, PH, nearest=True)
    side(f, "Zoom in...", ["%d x %d pixels on screen now" % (cw, ch), "", "The squares are the pixels."])
    frames.append(f)
crop = nature[y0:y0 + ch, x0:x0 + cw]
gcrop = gray[y0:y0 + ch, x0:x0 + cw]
f = frame(TITLE)
cwp, chp = PW / cw, PH / ch
for r in range(ch):
    for c in range(cw):
        v = int(gcrop[r, c])
        f.rect(PX + c * cwp, PY + r * chp, PX + (c + 1) * cwp, PY + (r + 1) * chp, fill=D.gray_fill(v), outline=(150, 160, 166), w=0.6)
        f.text(PX + (c + .5) * cwp, PY + (r + .5) * chp, str(v), 12, "mono", D.on_gray(v), anchor="mm")
side(f, "...and it is only numbers.", ["The same squares, in gray:", "0 is black, 255 is white.", "",
                                      "That is all a computer ever", "stores for a picture."])
frames += [f] * 6
sub = nature[y0 + 2:y0 + 6, x0 + 3:x0 + 9]
f = frame(TITLE)
cwp, chp = PW / 6, PH / 4
for r in range(4):
    for c in range(6):
        B, G, R = [int(v) for v in sub[r, c]]
        f.rect(PX + c * cwp, PY + r * chp, PX + (c + 1) * cwp, PY + (r + 1) * chp, fill=(R, G, B), outline=(150, 160, 166), w=0.8)
        ink = WHITE if 0.299 * R + 0.587 * G + 0.114 * B < 128 else INK
        for k, (lab, val) in enumerate((("B", B), ("G", G), ("R", R))):
            f.text(PX + (c + .5) * cwp, PY + (r + .5) * chp + (k - 1) * 20, "%s %3d" % (lab, val), 12.5, "mono", ink, anchor="mm")
side(f, "In colour: three numbers a pixel.", ["How much Blue, Green and Red,", "each from 0 to 255.", "",
                                             "OpenCV keeps them in that order:", "B, G, R -- not R, G, B."])
frames += [f] * 7
D.save_gif(frames, os.path.join(OUT, "zoom.gif"), ms=380)

# ------------------------------------------------------------ resolution.png
f = frame("Resolution: how many pixels there are", 330)
for k, (w, h) in enumerate(((16, 11), (48, 32), (160, 106), (IW, IH))):
    small = cv2.resize(nature, (w, h), interpolation=cv2.INTER_AREA)
    x = 24 + k * 232
    f.image(small, x, 70, 220, 146, nearest=True)
    f.text(x + 110, 234, "%d x %d" % (w, h), 14, "monob", INK, anchor="ma")
    f.text(x + 110, 256, "%s pixels" % format(w * h, ","), 13, "mono", QUIET, anchor="ma")
f.text(24, 296, "More pixels: more detail, and more numbers to store. A 1280 x 768 screen shows %s pixels." % format(1280 * 768, ","), 15, "serif", INK)
f.im.save(os.path.join(OUT, "resolution.png"), optimize=True)

# ----------------------------------------------------------------- pixel.png
hsv = cv2.cvtColor(nature, cv2.COLOR_BGR2HSV)
gf = gray.astype(np.float32)
texture = np.sqrt(np.maximum(cv2.blur(gf * gf, (9, 9)) - cv2.blur(gf, (9, 9)) ** 2, 0))
score = hsv[:, :, 1].astype(float) * (hsv[:, :, 2] > 120) * (texture > 25)
score[:40], score[-40:], score[:, :40], score[:, -40:] = 0, 0, 0, 0
py_, px_ = np.unravel_index(int(score.argmax()), score.shape)
B0, G0, R0 = [int(v) for v in nature[py_, px_]]
patch = nature[py_ - 4:py_ + 5, px_ - 4:px_ + 5]
f = frame("One pixel, three numbers", 360)
f.grid(np.zeros((9, 9)), 24, 84, 26, lambda r, c, v: bgr(tuple(int(t) for t in patch[r, c])), line=(200, 205, 210))
f.rect(24 + 4 * 26, 84 + 4 * 26, 24 + 5 * 26, 84 + 5 * 26, outline=FLAG, w=3)
f.text(24, 332, "image[%d, %d]" % (py_, px_), 14, "monob", INK)
for k, (lab, val, col) in enumerate((("B", B0, (50, 100, 230)), ("G", G0, (40, 160, 80)), ("R", R0, (215, 60, 60)))):
    y = 110 + k * 62
    f.text(300, y + 14, lab, 20, "monob", INK, anchor="lm")
    f.rect(330, y, 330 + 340, y + 28, fill=(236, 240, 242))
    f.rect(330, y, 330 + max(2, 340 * val / 255), y + 28, fill=col)
    f.text(684, y + 14, str(val), 18, "monob", INK, anchor="lm")
f.rect(760, 90, 930, 260, fill=(R0, G0, B0), outline=RULE, w=1)
f.text(845, 280, "[%d, %d, %d]" % (B0, G0, R0), 15, "monob", INK, anchor="ma")
f.text(300, 332, "Three numbers from 0 to 255: 256 x 256 x 256 = %s possible colours." % format(256 ** 3, ","), 15, "serif", INK)
f.im.save(os.path.join(OUT, "pixel.png"), optimize=True)

# ------------------------------------------------------------------- mix.gif
KEYS = [("black", (0, 0, 0)), ("red", (0, 0, 255)), ("yellow", (0, 255, 255)), ("green", (0, 255, 0)),
        ("cyan", (255, 255, 0)), ("blue", (255, 0, 0)), ("magenta", (255, 0, 255)), ("white", (255, 255, 255)),
        ("gray", (128, 128, 128)), ("orange", (0, 165, 255)), ("black", (0, 0, 0))]


def mix_frame(bgr_val, name):
    f = frame("Mixing light: every colour is three numbers", 380)
    for k, (lab, col) in enumerate((("B", (50, 100, 230)), ("G", (40, 160, 80)), ("R", (215, 60, 60)))):
        y = 110 + k * 76
        v = bgr_val[k]
        f.text(40, y + 16, lab, 22, "monob", INK, anchor="lm")
        f.rect(80, y, 480, y + 32, fill=(236, 240, 242))
        f.rect(80, y, 80 + max(2, 400 * v / 255), y + 32, fill=col)
        f.text(500, y + 16, "%3d" % v, 20, "monob", INK, anchor="lm")
    B, G, R = bgr_val
    f.rect(620, 84, 900, 300, fill=(int(R), int(G), int(B)), outline=RULE, w=1)
    f.text(760, 326, name, 22, "bold", INK, anchor="ma")
    f.text(760, 358, "(B, G, R) = (%d, %d, %d)" % (B, G, R), 15, "mono", QUIET, anchor="ma")
    return f


frames = []
for (n1, c1), (n2, c2) in zip(KEYS, KEYS[1:]):
    frames += [mix_frame(c1, n1)] * 5
    for t in np.linspace(0, 1, 7)[1:-1]:
        frames.append(mix_frame(tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2)), ""))
D.save_gif(frames, os.path.join(OUT, "mix.gif"), ms=110)

# -------------------------------------------------------------- channels.gif
b_, g_, r_ = cv2.split(nature)
zero = np.zeros_like(b_)
SW, SH, SX = 288, 191, [24, 336, 648]


def chan_frame(xs, imgs, labels, note):
    f = frame("A colour picture is three grayscale pictures stacked", 400)
    for x, im, lab in zip(xs, imgs, labels):
        f.image(im, x, 90, SW, SH)
        if lab:
            f.text(x + SW / 2, 300, lab, 15, "monob", INK, anchor="ma")
    f.text(24, 356, note, 16, "serif", INK)
    return f


frames = [chan_frame([336], [nature], ["image"], "One colour photo.")] * 4
for t in np.linspace(0, 1, 7):
    xs = [336 + (s - 336) * t for s in SX]
    frames.append(chan_frame(xs, [b_, g_, r_], ["B", "G", "R"] if t == 1 else [None] * 3,
                             "cv2.split(image) pulls it apart..."))
frames += [chan_frame(SX, [b_, g_, r_], ["B", "G", "R"], "...into three grayscale pictures. Bright means a lot of that colour.")] * 6
tinted = [cv2.merge([b_, zero, zero]), cv2.merge([zero, g_, zero]), cv2.merge([zero, zero, r_])]
frames += [chan_frame(SX, tinted, ["B, with G and R set to 0", "G alone", "R alone"], "Put each back with two black channels to see it in its own colour.")] * 6
for t in np.linspace(0, 1, 7):
    xs = [s + (336 - s) * t for s in SX]
    frames.append(chan_frame(xs, tinted, [None] * 3, "cv2.merge([B, G, R]) stacks them back..."))
merged = cv2.merge([b_, g_, r_])
assert np.array_equal(merged, nature)
frames += [chan_frame([336], [merged], ["cv2.merge([B, G, R])"], "...and the photo comes back exactly, number for number.")] * 6
D.save_gif(frames, os.path.join(OUT, "channels.gif"), ms=160)

# -------------------------------------------------------------- bgr_trap.png
red = np.argwhere((logo[:, :, 2] > 200) & (logo[:, :, 1] < 60) & (logo[:, :, 0] < 60))
ry, rx = [int(v) for v in red[len(red) // 2]]
f = frame("OpenCV is BGR, not RGB", 444)
f.image(logo, 24, 70, 360, 318)
f.image(logo[:, :, ::-1].copy(), 420, 70, 360, 318)
f.text(204, 76 + 318 + 8, "cv2.imshow(\"logo\", image)", 13, "mono", INK, anchor="ma")
f.text(600, 76 + 318 + 8, "plt.imshow(image)  -- red and blue swapped", 13, "mono", FLAG, anchor="ma")
f.text(808, 90, "One pixel of the", 15, "serif", INK)
f.text(808, 112, "red ring:", 15, "serif", INK)
f.text(808, 142, "image[%d, %d]" % (ry, rx), 13, "monob", INK)
f.text(808, 164, "= %s" % list(int(v) for v in logo[ry, rx]), 13, "monob", INK)
f.text(808, 200, "Blue first. Any", 15, "serif", INK)
f.text(808, 222, "library that expects", 15, "serif", INK)
f.text(808, 244, "RGB shows red as", 15, "serif", INK)
f.text(808, 266, "blue. Convert first:", 15, "serif", INK)
f.text(808, 296, "cv2.cvtColor(image,", 12, "mono", MARK)
f.text(808, 314, " cv2.COLOR_BGR2RGB)", 12, "mono", MARK)
f.im.save(os.path.join(OUT, "bgr_trap.png"), optimize=True)

# ------------------------------------------------------------ models_a/b.png
ycc = cv2.cvtColor(nature, cv2.COLOR_BGR2YUV)
lab = cv2.cvtColor(nature, cv2.COLOR_BGR2LAB)
fl = nature.astype(np.float64) / 255
Kc = 1 - fl.max(axis=2)
den = np.where(1 - Kc < 1e-6, 1, 1 - Kc)
ink = lambda arr: (255 - np.clip(arr, 0, 1) * 255).astype(np.uint8)
cmyk = [ink((1 - fl[:, :, 2] - Kc) / den), ink((1 - fl[:, :, 1] - Kc) / den), ink((1 - fl[:, :, 0] - Kc) / den), ink(Kc)]
ROWS_A = [("BGR", ["how cv2.imread", "hands it to you"], [(nature, "the image"), (b_, "B"), (g_, "G"), (r_, "R")]),
          ("Gray", ["one number a pixel:", "0.299R + 0.587G + 0.114B"], [(gray, "COLOR_BGR2GRAY")]),
          ("HSV", ["colour, purity, brightness:", "the one for picking colours"], [(hsv[:, :, k], n) for k, n in enumerate(("H", "S", "V"))])]
ROWS_B = [("YUV", ["brightness, then two", "colour differences: video"], [(ycc[:, :, k], n) for k, n in enumerate(("Y", "U", "V"))]),
          ("L*a*b* (CIE)", ["built to match how eyes", "judge colour differences"], [(lab[:, :, k], n) for k, n in enumerate(("L*", "a*", "b*"))]),
          ("CMYK", ["ink for printing. OpenCV", "has no converter: done by hand"], [(im, n + " (dark = more ink)") for im, n in zip(cmyk, ("C", "M", "Y", "K"))])]


def models(rows, title, name):
    f = frame(title, 64 + 3 * 150)
    for r, (label, notes, panels) in enumerate(rows):
        y = 64 + r * 150
        f.text(24, y + 20, label, 18, "bold", INK)
        for k, note in enumerate(notes):
            f.text(24, y + 48 + k * 20, note, 12, "serif", QUIET)
        for k, (im, cap) in enumerate(panels):
            x = 200 + k * 186
            f.image(im, x, y, 176, 117)
            f.text(x + 88, y + 122, cap, 11.5, "mono", INK, anchor="ma")
    f.im.save(os.path.join(OUT, name), optimize=True)


models(ROWS_A, "Colour spaces, part 1: the ones you will use most", "models_a.png")
models(ROWS_B, "Colour spaces, part 2: video, the eye, and print", "models_b.png")

# ----------------------------------------------------------------------- deck
kind = type(nature).__module__ + "." + type(nature).__name__
slides = [
    deck.title("Qafza advanced course, Computer Vision chapter 2", "Computer Vision Fundamentals",
               "What an image really is, what a pixel holds, how colour is stored, and the library that reads it."),
    deck.toc("Four parts", [(1, "What an image is.", "A table of numbers."),
                            (2, "What a pixel is.", "Three numbers, 0 to 255."),
                            (3, "Colour channels and spaces.", "BGR, gray, HSV and the rest."),
                            (4, "What OpenCV is.", "The library, and why everyone uses it.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.pic(1, "zoom.gif", "Zoom far enough into any photo and you reach a <b>grid of numbers</b>. That grid is all the computer has."),
    deck.pic(1, "resolution.png", "<b>Resolution</b> is how many pixels the grid has. More pixels, more detail &mdash; and more numbers to process."),
    deck.pic(2, "pixel.png", "A <b>pixel</b> is the smallest piece of a picture: how much blue, green and red, each from 0 to 255."),
    deck.pic(2, "mix.gif", "Every colour on a screen is a mix of those three lights. All three off is black; all three full is white."),
    deck.table(2, "One pixel, in code", ("you write", "what you get"),
               [("image[y, x]", "the three numbers of one pixel, in the order <b>[B, G, R]</b>"),
                ("image[y, x, 2]", "just the red number"),
                ("0 ... 255", "each number fits in one byte: the type is <b>uint8</b>"),
                ("image.shape", "(rows, columns, channels): <b>height first</b>")]),
    deck.pic(3, "channels.gif", "A <b>channel</b> is one grayscale picture. A colour image is three of them stacked, one per colour."),
    deck.pic(3, "bgr_trap.png", "OpenCV reads colour as <b>B, G, R</b>. Hand that straight to a library that expects R, G, B and red turns blue."),
    deck.pic(3, "models_a.png", "A <b>colour space</b> is a choice of which three numbers describe a colour. <b>HSV</b> is the one for picking out a colour, because it keeps the colour apart from the brightness."),
    deck.pic(3, "models_b.png", "The same photo in three more spaces: video keeps brightness first, L*a*b* follows the eye, CMYK describes ink."),
    deck.text(4, "The library", ["<b>OpenCV</b> is an open-source library for computer vision, machine learning and image processing, built to run in <b>real time</b>.",
                                 "It is free, runs on every major platform, and businesses may use and change the code &mdash; which is why it became the default.",
                                 "It reads images straight into <b>NumPy arrays</b>, so any maths you know works on a picture, and it can run TensorFlow, PyTorch and Caffe models directly."]),
    deck.table(4, "An image is a NumPy array", ("you write", "what nature.jpg gives"),
               [("type(image)", "<b>%s</b> &mdash; the same array NumPy uses for any table of numbers" % kind),
                ("image.shape", "<b>(%d, %d, 3)</b> &mdash; rows, columns, channels" % (IH, IW)),
                ("image.dtype", "<b>%s</b> &mdash; whole numbers from 0 to 255" % nature.dtype),
                ("image[29, 210]", "<b>%s</b> &mdash; blue, green and red of one pixel" % list(int(v) for v in nature[29, 210])),
                ("image.mean()", "<b>%.1f</b> &mdash; any NumPy maths works on a picture" % nature.mean())]),
    '<section class="slide" data-part="4">\n  <h2>Runs almost anywhere</h2>\n'
    '  <div style="display:grid;grid-template-columns:1fr 1fr 1.3fr;gap:30px">\n'
    '    <div><b style="font-size:22px;display:block;margin-bottom:10px">Languages</b><p style="font-size:19px;line-height:1.75">Python<br>C++<br>C<br>Java<br>Android SDK<br>MATLAB / Octave</p></div>\n'
    '    <div><b style="font-size:22px;display:block;margin-bottom:10px">Operating systems</b><p style="font-size:19px;line-height:1.75">Windows<br>Linux<br>macOS<br>Android<br>FreeBSD, NetBSD, OpenBSD</p></div>\n'
    '    <div><b style="font-size:22px;display:block;margin-bottom:10px">Used for</b><p style="font-size:19px;line-height:1.75">face recognition<br>surveillance<br>counting people and vehicles<br>defect inspection<br>stitching images together<br>driverless-car navigation</p></div>\n'
    '  </div>\n</section>',
]
deck.build(os.path.join(HERE, "chapter_2.html"), "Chapter 2, Computer Vision Fundamentals", slides, parts=4)
