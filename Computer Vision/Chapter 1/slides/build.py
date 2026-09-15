"""Chapter 1 slides:  python3 build.py   (needs OpenCV, NumPy, Pillow)

Every picture in images/ is made here by running OpenCV on the course photos. The deck
shell -- keys, part jumps and the whiteboard -- comes from ../../slides_kit.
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


coins = load("Chapter 4", "coins.jpg")
nature = load("Chapter 4", "session 1", "images", "nature.jpg")
logo = load("Chapter 3", "session 2", "images", "OpenCV_Logo.png")
elon = load("Chapter 3", "session 2", "images", "elon.jpg")

gray = cv2.cvtColor(coins, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (11, 11), 0)
edges = cv2.dilate(cv2.Canny(blurred, 30, 150), None, iterations=2)
objects = [c for c in cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
           if cv2.contourArea(c) > 500]
assert len(objects) == 12, len(objects)
boxes = [cv2.boundingRect(c) for c in objects]
IH, IW = coins.shape[:2]
PX, PY, PW, PH = 24, 74, 520, 369
RX = 578


def frame(title, h=460):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    return f


def side(f, head, lines, y=96):
    f.text(RX, y, head, 19, "bold", INK)
    for k, line in enumerate(lines):
        f.text(RX, y + 38 + k * 25, line, 15.5, "serif", INK)


def with_boxes(img, n):
    out = img.copy()
    for (x, y, w, h) in boxes[:n]:
        cv2.rectangle(out, (x, y), (x + w, y + h), bgr(GREEN), 3)
    return out


# ------------------------------------------------------------------ sees.gif
largest = max(range(len(objects)), key=lambda i: cv2.contourArea(objects[i]))
bx, by, bw, bh = boxes[largest]
tx, ty = bx + bw // 2, by + 6
TITLE = "What you see, and what the computer gets"
frames = []
f = frame(TITLE)
f.image(coins, PX, PY, PW, PH)
side(f, "You see coins.", ["A photograph of a table.", "", "The computer is handed", "something very different."])
frames += [f] * 4
STEPS = 9
for t in range(1, STEPS + 1):
    cw = int(round(IW * (14 / IW) ** (t / STEPS)))
    ch = int(round(cw * PH / PW))
    x0 = int(np.clip(tx - cw // 2, 0, IW - cw))
    y0 = int(np.clip(ty - ch // 2, 0, IH - ch))
    f = frame(TITLE)
    f.image(coins[y0:y0 + ch, x0:x0 + cw], PX, PY, PW, PH, nearest=True)
    side(f, "Zoom in...", ["%d x %d pixels on screen now" % (cw, ch), "", "Each little square is one pixel."])
    frames.append(f)
g = gray[y0:y0 + ch, x0:x0 + cw]
f = frame(TITLE)
cwp, chp = PW / g.shape[1], PH / g.shape[0]
for r in range(g.shape[0]):
    for c in range(g.shape[1]):
        v = int(g[r, c])
        f.rect(PX + c * cwp, PY + r * chp, PX + (c + 1) * cwp, PY + (r + 1) * chp,
               fill=D.gray_fill(v), outline=(150, 160, 166), w=0.6)
        f.text(PX + (c + .5) * cwp, PY + (r + .5) * chp, str(v), 11.5, "mono", D.on_gray(v), anchor="mm")
side(f, "The computer gets numbers.", ["%d rows x %d columns x 3 colours" % (IH, IW),
                                      "= %s numbers, each 0 to 255." % format(IH * IW * 3, ","), "",
                                      "These are the gray values of the", "squares you just zoomed into.",
                                      "Nothing in them says \"coin\"."])
frames += [f] * 6
for n in (3, 6, 9, 12):
    f = frame(TITLE)
    f.image(with_boxes(coins, n), PX, PY, PW, PH)
    side(f, "Computer vision finds the meaning.", ["Edges, then outlines, then boxes:", "%d of 12 found" % n])
    frames.append(f)
f = frame(TITLE)
f.image(with_boxes(coins, 12), PX, PY, PW, PH)
f.rect(PX + 12, PY + 12, PX + 150, PY + 54, fill=WHITE, outline=GREEN, w=2, r=4)
f.text(PX + 81, PY + 33, "12 coins", 20, "bold", INK, anchor="mm")
side(f, "An answer: 12 coins.", ["From %s numbers to one fact" % format(IH * IW * 3, ","),
                               "a program can act on.", "", "That is computer vision."])
frames += [f] * 7
D.save_gif(frames, os.path.join(OUT, "sees.gif"), ms=420)

# ----------------------------------------------------------- three_steps.gif
contoured = coins.copy()
cv2.drawContours(contoured, objects, -1, bgr(GREEN), 3)
STAGES = [(0, coins, "image = cv2.imread(\"coins.jpg\")", ["A file or a camera: either way the", "result is %d x %d x 3 numbers." % (IH, IW)]),
          (1, gray, "cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)", ["Colour is not needed to find", "outlines: keep one number a pixel."]),
          (1, blurred, "cv2.GaussianBlur(gray, (11, 11), 0)", ["Smooth away the engraving, so", "only the real outlines remain."]),
          (1, edges, "cv2.Canny, then cv2.dilate", ["Keep only where the brightness jumps,", "and thicken it so outlines close."]),
          (2, contoured, "cv2.findContours(edges, ...)", ["Every closed outline is one object."]),
          (2, with_boxes(coins, 12), "len(objects)  ->  12", ["The answer: 12 coins.", "Chapter 4 builds a counter like this."])]
NAMES = ["1  acquire", "2  process", "3  understand"]
frames = []
for stage, img, code, lines in STAGES:
    f = frame("Every project: acquire, process, understand")
    f.image(img, PX, PY, PW, PH)
    for j, nm in enumerate(NAMES):
        on = j == stage
        f.text(RX, 100 + j * 34, nm, 18, "monob" if on else "mono", FLAG if on else (INK if j < stage else QUIET))
    f.text(RX, 222, code, 12.5, "mono", INK)
    for k, line in enumerate(lines):
        f.text(RX, 256 + k * 25, line, 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "three_steps.gif"), ms=1900)


# -------------------------------------------------------------- timeline.gif
def blank(value=255):
    return np.full((220, 300, 3), value, np.uint8)


def fit(img):
    out = blank()
    h, w = img.shape[:2]
    s = min(300 / w, 220 / h)
    im = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    y0, x0 = (220 - im.shape[0]) // 2, (300 - im.shape[1]) // 2
    out[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
    return out


def ill_edges():
    g2 = cv2.GaussianBlur(cv2.cvtColor(nature, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return fit(255 - cv2.Canny(g2, 80, 180))


def ill_ai():
    c = blank()
    layers, xs_ = [[60, 110, 160], [45, 90, 135, 180], [110]], [70, 150, 230]
    for li in range(2):
        for a in layers[li]:
            for b in layers[li + 1]:
                cv2.line(c, (xs_[li], a), (xs_[li + 1], b), (190, 196, 200), 1, cv2.LINE_AA)
    for li, col in enumerate(layers):
        for yy in col:
            cv2.circle(c, (xs_[li], yy), 11, bgr(MARK), -1, cv2.LINE_AA)
    return c


def ill_cube():
    c = blank()
    front = [(70, 80), (170, 80), (170, 180), (70, 180)]
    back = [(x + 60, y - 45) for x, y in front]
    for pts, col in ((front, INK), (back, MARK)):
        for p, q in zip(pts, pts[1:] + pts[:1]):
            cv2.line(c, p, q, bgr(col), 2, cv2.LINE_AA)
    for p, q in zip(front, back):
        cv2.line(c, p, q, bgr(QUIET), 2, cv2.LINE_AA)
    return c


def ill_ocr():
    c = blank(245)
    cv2.putText(c, "INVOICE No. 1974", (14, 90), cv2.FONT_HERSHEY_DUPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(c, "TOTAL  250.00", (14, 150), cv2.FONT_HERSHEY_DUPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    ink = (cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8)
    for x, y, w, h, a in cv2.connectedComponentsWithStats(ink)[2][1:]:
        if a > 15:
            cv2.rectangle(c, (int(x) - 2, int(y) - 2), (int(x + w) + 1, int(y + h) + 1), bgr(GREEN), 1)
    return c


def ill_layers():
    c = blank()
    x, y, w, h = boxes[largest]
    crop = cv2.resize(coins[y:y + h, x:x + w], (80, 80), interpolation=cv2.INTER_AREA)
    cg = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    e = 255 - cv2.Canny(cv2.GaussianBlur(cg, (3, 3), 0), 60, 150)
    shape = np.where(cg < 200, 60, 255).astype(np.uint8)
    for k, (im, lab) in enumerate(((e, "edges"), (shape, "shapes"), (crop, "objects"))):
        im3 = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
        xx = 12 + k * 100
        c[60:140, xx:xx + 80] = im3
        cv2.rectangle(c, (xx, 60), (xx + 79, 139), (200, 205, 210), 1)
        cv2.putText(c, lab, (xx + 4, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr(INK), 1, cv2.LINE_AA)
        if k < 2:
            cv2.arrowedLine(c, (xx + 83, 100), (xx + 97, 100), bgr(QUIET), 2, tipLength=0.4)
    return c


def ill_face():
    c = blank(240)
    cv2.ellipse(c, (150, 115), (55, 70), 0, 0, 360, (150, 185, 225), -1, cv2.LINE_AA)
    for ex in (128, 172):
        cv2.circle(c, (ex, 100), 7, (50, 50, 50), -1, cv2.LINE_AA)
    cv2.ellipse(c, (150, 145), (22, 11), 0, 0, 180, (60, 60, 120), 3, cv2.LINE_AA)
    cv2.rectangle(c, (88, 38), (212, 194), bgr(GREEN), 3)
    cv2.putText(c, "face", (90, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr(GREEN), 2, cv2.LINE_AA)
    return c


def ill_imagenet():
    c = blank()
    rng = np.random.default_rng(3)
    for k in range(12):
        src = (nature, coins, logo, elon)[k % 4]
        h, w = src.shape[:2]
        s = int(min(h, w) * 0.45)
        y, x = int(rng.integers(0, h - s)), int(rng.integers(0, w - s))
        r, col = divmod(k, 4)
        c[8 + r * 70:76 + r * 70, 6 + col * 73:76 + col * 73] = cv2.resize(src[y:y + s, x:x + s], (70, 68), interpolation=cv2.INTER_AREA)
    return c


def ill_alexnet():
    c = blank()
    for k, (err, col, lab) in enumerate(((25.8, (195, 188, 178), "2011"), (16.4, bgr(MARK), "2012, a CNN"))):
        x, top = 60 + k * 120, int(180 - err * 5.5)
        cv2.rectangle(c, (x, top), (x + 70, 180), col, -1)
        cv2.putText(c, "%.1f%%" % err, (x + 2, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr(INK), 2, cv2.LINE_AA)
        cv2.putText(c, lab, (x, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr(INK), 1, cv2.LINE_AA)
    return c


EVENTS = [(1959, ill_edges, ["A cat's brain answers to hard edges", "and lines first. The same year,", "image scanning appears."]),
          (1960, ill_ai, ["AI becomes an academic field, and", "human vision is one of the first", "problems it takes on."]),
          (1963, ill_cube, ["Computers turn flat 2D images", "into 3D shapes."]),
          (1974, ill_ocr, ["OCR reads printed text in any typeface;", "ICR reads handwriting. Invoices and", "number plates follow."]),
          (1982, ill_layers, ["Marr: vision is built up in layers,", "edges first and objects last.", "Fukushima's Neocognitron (1980) already", "had convolution-like layers."]),
          (2001, ill_face, ["Viola and Jones: faces found in", "real time on an ordinary camera."]),
          (2010, ill_imagenet, ["The ImageNet challenge begins: over", "a million labelled photos, 1,000 classes."]),
          (2012, ill_alexnet, ["AlexNet, a CNN, cuts the winning error", "from 25.8% to 16.4%. Deep learning", "takes over computer vision."])]
XS = [80 + k * (800 / 7) for k in range(len(EVENTS))]


def timeline_frame(k):
    f = frame("Sixty years, eight jumps", 440)
    f.line(60, 100, 900, 100, RULE, 2)
    for j, (yr, _, _) in enumerate(EVENTS):
        done = k is None or j <= k
        col = FLAG if j == k else (MARK if done else (205, 212, 216))
        f.dot(XS[j], 100, 9 if j == k else 6, col)
        f.text(XS[j], 74, str(yr), 14, "monob" if j == k else "mono", col if done else QUIET, anchor="ma")
    if k is None:
        f.text(60, 170, "Every jump is still in this course.", 26, "bold", INK)
        for n, line in enumerate(["Edges (1959) are chapter 4.", "Convolutional layers (1982) are chapter 5.",
                                  "ImageNet and AlexNet (2010, 2012) are why chapter 6",
                                  "starts from models that were already trained."]):
            f.text(60, 226 + n * 32, line, 19, "serif", INK)
    else:
        yr, ill, lines = EVENTS[k]
        f.image(ill(), 60, 150, 300, 220)
        f.text(400, 150, str(yr), 40, "bold", INK)
        for n, line in enumerate(lines):
            f.text(400, 214 + n * 30, line, 18, "serif", INK)
    return f


D.save_gif([timeline_frame(k) for k in range(len(EVENTS))] + [timeline_frame(None)],
           os.path.join(OUT, "timeline.gif"), ms=2600)

# -------------------------------------------------------------- branches.gif
mask = np.zeros((IH, IW), np.uint8)
cv2.drawContours(mask, objects, -1, 255, -1)
share = (mask > 0).mean()
seg = coins.copy()
seg[mask > 0] = (0.45 * coins[mask > 0] + 0.55 * np.array(bgr(MARK))).astype(np.uint8)


def centres(objs):
    out = []
    for c in objs:
        m = cv2.moments(c)
        out.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    return np.array(out)


DX, DY = 25, -15
frame2 = cv2.warpAffine(coins, np.float32([[1, 0, DX], [0, 1, DY]]), (IW, IH), borderValue=(255, 255, 255))
e2 = cv2.dilate(cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY), (11, 11), 0), 30, 150), None, iterations=2)
obj2 = [c for c in cv2.findContours(e2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2] if cv2.contourArea(c) > 500]
a, b = centres(objects), centres(obj2)
near = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).argmin(axis=1)
move = np.median(b[near] - a, axis=0)
assert np.allclose(move, (DX, DY), atol=3), move
tracked = frame2.copy()
for (x1, y1), (x2, y2) in zip(a, b[near]):
    cv2.arrowedLine(tracked, (int(x1), int(y1)), (int(x2), int(y2)), bgr(FLAG), 3, tipLength=0.5)
labelled = coins.copy()
cv2.rectangle(labelled, (14, 14), (170, 66), (255, 255, 255), -1)
cv2.rectangle(labelled, (14, 14), (170, 66), bgr(MARK), 3)
cv2.putText(labelled, "coins", (32, 52), cv2.FONT_HERSHEY_DUPLEX, 1.2, bgr(INK), 2, cv2.LINE_AA)
BRANCHES = [("1  classification", labelled, "What is in this picture?", ["One label for the whole image: \"coins\".", "Chapters 5 and 6 train models for this."]),
            ("2  detection", with_boxes(coins, 12), "Where is each object?", ["A box around every one: 12 boxes.", "Chapter 4 counts coins this way;", "chapter 6 does it with YOLO."]),
            ("3  segmentation", seg, "Which pixels belong to a coin?", ["Every pixel sorted: %d%% are coin." % round(share * 100), "Chapter 6 does this for people."]),
            ("4  tracking", tracked, "Where did each one go?", ["The camera moved. Match each coin to", "the nearest one in the next frame:", "all 12 moved (%d, %d) pixels." % (round(move[0]), round(move[1]))])]
frames = []
for k, (_, img, question, lines) in enumerate(BRANCHES):
    f = frame("Four branches: the same photo, four questions")
    f.image(img, PX, PY, PW, PH)
    for j, (nm, *_rest) in enumerate(BRANCHES):
        on = j == k
        f.text(RX, 96 + j * 30, nm, 16, "monob" if on else "mono", FLAG if on else (INK if j < k else QUIET))
    f.text(RX, 240, question, 19, "bold", INK)
    for n, line in enumerate(lines):
        f.text(RX, 276 + n * 25, line, 15.5, "serif", INK)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "branches.gif"), ms=2600)

# ------------------------------------------------------ processing_vs_vision.gif
diameter = max(2 * cv2.minEnclosingCircle(c)[1] for c in objects)
ys = np.sort(a[:, 1])
rows = 1 + int((np.diff(ys) > 50).sum())
PAIRS = [(cv2.filter2D(coins, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])), "cv2.filter2D(image, -1, sharpen)", "sharpened", "12 coins"),
         (cv2.GaussianBlur(coins, (21, 21), 0), "cv2.GaussianBlur(image, (21, 21), 0)", "blurred", "%d%% of the picture is coin" % round(share * 100)),
         (cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)", "grayscale", "the largest coin is %d px across" % round(diameter)),
         (cv2.flip(coins, 1), "cv2.flip(image, 1)", "mirrored", "the coins sit in %d rows" % rows)]
frames = []
for img, code, name, answer in PAIRS:
    f = frame("Image processing gives an image; computer vision gives an answer", 420)
    f.image(coins, 24, 110, 300, 213)
    f.text(174, 336, "the input", 14, "serif", QUIET, anchor="ma")
    f.arrow(334, 190, 430, 150, QUIET, 2, 9)
    f.arrow(334, 250, 430, 320, QUIET, 2, 9)
    f.image(img, 440, 70, 236, 168)
    f.text(700, 84, "image processing", 17, "bold", INK)
    f.text(700, 110, "an image comes out", 15, "serif", QUIET)
    f.text(700, 146, name, 17, "bold", MARK)
    f.text(440, 248, code, 12.5, "mono", QUIET)
    f.text(440, 280, "computer vision: an answer comes out", 15, "bold", INK)
    f.rect(440, 300, 936, 390, fill=WHITE, outline=GREEN, w=2, r=6)
    f.text(688, 345, answer, 26, "bold", INK, anchor="mm")
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "processing_vs_vision.gif"), ms=1900)

# ----------------------------------------------------------------------- deck
APPS = [("Transportation", ["self-driving cars", "pedestrian detection", "parking occupancy", "traffic flow analysis", "road condition monitoring"]),
        ("Healthcare", ["X-ray analysis", "CT and MRI", "cancer detection"]),
        ("Manufacturing", ["defect inspection", "reading text and barcodes"]),
        ("Agriculture", ["crop and yield monitoring", "insect detection", "livestock health", "plant disease detection"])]
apps_html = "".join('<div><b style="font-size:24px;display:block;margin-bottom:10px">%s</b>'
                    '<p style="font-size:18px;line-height:1.7">%s</p></div>' % (name, "<br>".join(items))
                    for name, items in APPS)
slides = [
    deck.title("Qafza advanced course, Computer Vision chapter 1", "Introduction to Computer Vision",
               "What it means for a computer to see, how every project works, and how we got here."),
    deck.toc("Five parts", [(1, "What computer vision is.", "Numbers in, meaning out."),
                            (2, "How it works.", "Acquire, process, understand."),
                            (3, "Sixty years, eight jumps.", "From a cat's brain to AlexNet."),
                            (4, "Four branches.", "Classify, detect, segment, track."),
                            (5, "Where it runs.", "Four industries, and the rest of this course.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.pic(1, "sees.gif", "To a computer a photo is only numbers. <b>Computer vision</b> turns those numbers back into meaning &mdash; and then acts on it."),
    deck.pic(1, "processing_vs_vision.gif", "<b>Image processing</b> hands back another image. <b>Computer vision</b> hands back an answer. Most projects need both."),
    deck.pic(2, "three_steps.gif", "Every project in this course walks the same three steps: <b>acquire</b> the image, <b>process</b> it, <b>understand</b> it."),
    deck.table(2, "The three steps", ("step", "what happens"),
               [("1 acquire", "a photo, a video frame or a 3D scan becomes an array of numbers &mdash; for training, often thousands of <b>labelled</b> images"),
                ("2 process", "clean it and pull out what matters: colour, blur, edges. A trained model does much of this for you"),
                ("3 understand", "decide what it is: a <b>label</b>, a <b>box</b>, a <b>mask</b> or a <b>count</b>")]),
    deck.pic(3, "timeline.gif", "Each jump is still in the code you will write: edges in chapter 4, convolutional layers in chapter 5, pretrained models in chapter 6."),
    deck.pic(4, "branches.gif", "The same photo, four different questions &mdash; and four different kinds of answer."),
    deck.table(4, "Four branches", ("branch", "answers the question"),
               [("classification", "<b>what</b> is in the picture? one label for the whole image"),
                ("detection", "<b>where</b> is each object? a box and a class for each one"),
                ("segmentation", "<b>which pixels</b> belong to each class? a mask"),
                ("tracking", "<b>where did it go</b>? the same object followed from frame to frame")]),
    '<section class="slide" data-part="5">\n  <h2>Where it already runs</h2>\n'
    '  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:26px;margin-top:10px">%s</div>\n</section>' % apps_html,
    deck.table(5, "What the rest of the course builds", ("chapter", "you will build"),
               [("2 fundamentals", "pixels, channels and colour spaces; what OpenCV is"),
                ("3 the toolbox", "read, draw, move, resize and mask images with OpenCV"),
                ("4 image processing", "blur, threshold, find edges and count objects"),
                ("5 CNNs", "networks that learn their own filters, and classify"),
                ("6 three tasks", "classification, detection and segmentation, served behind an API")]),
]
deck.build(os.path.join(HERE, "chapter_1.html"), "Chapter 1, Introduction to Computer Vision", slides, parts=5)
