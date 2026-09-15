import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "slides_kit"))
import numpy as np, cv2
from PIL import Image
import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN

HERE = os.path.dirname(os.path.abspath(__file__))
CH4 = os.path.dirname(os.path.dirname(HERE)) + os.sep          # Chapter 4/, where the session images live
OUT = os.path.join(os.path.dirname(HERE), "images")             # slides/images, what the decks load
W = 960
nature = cv2.imread(CH4 + "session 1/images/nature.jpg")
PW, PH = 216, 143

def panel_row(f, items, y, first_x=24, gap=12):
    for k, (lab, im, note) in enumerate(items):
        x = first_x + k * (PW + gap)
        f.image(im, x, y, PW, PH)
        f.text(x + PW / 2, y + PH + 18, lab, 13.5, "monob", INK, anchor="ma")
        if note:
            f.text(x + PW / 2, y + PH + 38, note, 13, "serif", QUIET, anchor="ma")

# ---------------------------------------------------------------- D1 BGR
b, g, r = cv2.split(nature)
f = Frame(W, 300)
f.text(24, 22, "BGR: three grayscale pictures of how much blue, green and red", 22, "bold")
f.text(24, 52, "for (name, chan) in zip((\"B\", \"G\", \"R\"), cv2.split(image))", 14, "mono", QUIET)
panel_row(f, [("image", nature, "OpenCV's order is B, G, R"), ("B", b, "the sky and water glow"),
              ("G", g, "the leaves glow"), ("R", r, "the animal glows")], 80)
f.im.save(os.path.join(OUT, "bgr_split.png"), optimize=True)

# ---------------------------------------------------------------- D2 HSV
hsv = cv2.cvtColor(nature, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)
f = Frame(W, 420)
f.text(24, 22, "HSV: which colour, how strong, how bright -- kept apart", 22, "bold")
f.text(24, 52, "hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)", 14, "mono", QUIET)
panel_row(f, [("image", nature, ""), ("H  (hue)", h, "which colour: a position on the wheel"),
              ("S  (saturation)", s, "how pure: gray is 0"), ("V  (value)", v, "how bright")], 80)
bar_w, bx, by = 912, 24, 318
hue = np.tile(np.linspace(0, 179, bar_w).astype(np.uint8), (26, 1))
bar = cv2.cvtColor(cv2.merge([hue, np.full_like(hue, 255), np.full_like(hue, 255)]), cv2.COLOR_HSV2BGR)
f.image(bar, bx, by, bar_w, 26, border=RULE)
for val, name in ((0, "red"), (30, "yellow"), (60, "green"), (90, "cyan"), (120, "blue"), (150, "magenta"), (179, "red again")):
    x = bx + val / 179 * bar_w
    f.line(x, by + 26, x, by + 32, QUIET, 1)
    f.text(x, by + 46, str(val), 12, "monob", INK, anchor="ma")
    f.text(x, by + 64, name, 12.5, "serif", QUIET, anchor="ma")
f.text(24, 278, "H runs 0 to 179 in OpenCV -- the 360 degrees of the colour wheel, halved to fit in one byte", 13.5, "serif", INK)
f.im.save(os.path.join(OUT, "hsv.png"), optimize=True)

# ---------------------------------------------------------------- D3 hue rotation gif
frames = []
for shift in list(range(0, 180, 18)) + [0]:
    rot = cv2.cvtColor(cv2.merge([((h.astype(int) + shift) % 180).astype(np.uint8), s, v]), cv2.COLOR_HSV2BGR)
    f = Frame(W, 420)
    f.text(24, 22, "Change only H, and every colour moves round the wheel", 22, "bold")
    f.text(24, 52, "hsv[:, :, 0] = (hsv[:, :, 0] + %3d) %% 180" % shift, 14, "mono", QUIET)
    f.image(nature, 24, 84, 450, 299)
    f.image(rot, 486, 84, 450, 299)
    f.text(249, 402, "the original", 14, "serif", QUIET, anchor="ma")
    f.text(711, 402, "hue + %d, same S and V" % shift, 14, "bold", INK, anchor="ma")
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "hue.gif"), ms=260, hold_first=900)

# ---------------------------------------------------------------- D4 LAB
lab = cv2.cvtColor(nature, cv2.COLOR_BGR2LAB)
L, A, B = cv2.split(lab)
gray = cv2.cvtColor(nature, cv2.COLOR_BGR2GRAY)
f = Frame(W, 330)
f.text(24, 22, "L*a*b*: lightness first, then two colour opponents", 22, "bold")
f.text(24, 52, "lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)", 14, "mono", QUIET)
panel_row(f, [("L*", L, "lightness, the way eyes judge it"), ("a*", A, "green (dark) to red (bright)"),
              ("b*", B, "blue (dark) to yellow (bright)"), ("gray", gray, "COLOR_BGR2GRAY, for comparison")], 80)
f.text(24, 300, "Equal steps in L*a*b* look like equal changes to a person, which is why colour-difference measures use it.", 14, "serif", INK)
f.im.save(os.path.join(OUT, "lab.png"), optimize=True)

names = ["bgr_split.png", "hsv.png", "hue.gif", "lab.png"]
thumbs = []
for n in names:
    im = Image.open(os.path.join(OUT, n))
    picks = [0, im.n_frames // 2, im.n_frames - 1] if getattr(im, "n_frames", 1) > 1 else [0]
    for fr in picks:
        im.seek(fr); t = im.convert("RGB"); t.thumbnail((480, 250)); thumbs.append(t)
sheet = Image.new("RGB", (970, 260 * ((len(thumbs) + 1) // 2)), (200, 200, 200))
for k, t in enumerate(thumbs):
    sheet.paste(t, ((k % 2) * 485, (k // 2) * 260))
sheet.save(os.path.join(HERE, "_contact_colour.png"))
for n in names:
    im = Image.open(os.path.join(OUT, n))
    print("%-16s %4d frames  %6.0f KB" % (n, getattr(im, "n_frames", 1), os.path.getsize(os.path.join(OUT, n)) / 1024))
print("hue range in nature.jpg: %d..%d" % (h.min(), h.max()))
