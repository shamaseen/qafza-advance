"""Chapter 6 slides:  python3 build.py   (needs OpenCV, NumPy, Pillow)

The chapter's notebooks run on PASCAL VOC, which is a 2 GB download. The pictures here use
drawn scenes instead, so the deck builds anywhere -- but every number on them is computed:
boxes from masks, IoU, NMS, Dice and the baselines all come from the code below.
"""
import os
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(CV, "slides_kit"))

import numpy as np
import cv2
import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, WHITE, MARK, FLAG, GREEN, FLAG_SOFT
import deck

OUT = os.path.join(HERE, "images")
os.makedirs(OUT, exist_ok=True)
W = 960
PURPLE = (150, 90, 200)
INST = [MARK, FLAG, GREEN, PURPLE]


def bgr(c):
    return (c[2], c[1], c[0])


def frame(title, h=460):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    return f


def lines_at(f, x, y, lines, px=15.5, gap=25, kind="serif", fill=INK):
    for k, line in enumerate(lines):
        f.text(x, y + k * gap, line, px, kind, fill)


# ------------------------------------------------------------ drawn scenes
H6, W6 = 240, 320


def person(cx, cy, hw, hh):
    m = np.zeros((H6, W6), np.uint8)
    cv2.ellipse(m, (cx, cy + hh // 5), (hw, int(hh * .8)), 0, 0, 360, 255, -1)
    cv2.circle(m, (cx, cy - int(hh * .62)), int(hw * .62), 255, -1)
    return m > 0


SCENE3 = [person(*p) for p in ((60, 140, 25, 62), (160, 132, 28, 70), (260, 146, 24, 58))]
TOUCH = [person(*p) for p in ((132, 138, 32, 66), (186, 138, 32, 66))]


def backdrop():
    img = np.zeros((H6, W6, 3), np.uint8)
    img[:] = np.linspace([232, 224, 214], [208, 204, 198], H6)[:, None, :].astype(np.uint8)
    img[196:] = (176, 184, 188)
    return img


def photo(masks):
    img = backdrop()
    for k, m in enumerate(masks):
        img[m] = (92 - k * 10, 84 - k * 8, 72)
    return img


def instances(masks):
    img = backdrop()
    for k, m in enumerate(masks):
        img[m] = bgr(INST[k % len(INST)])
    return img


def semantic(masks):
    img = backdrop()
    for m in masks:
        img[m] = (128, 128, 192)          # VOC's colour for class 15, person
    return img


def box_of(mask):                          # what torchvision's masks_to_boxes does
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def blobs(masks):
    union = np.zeros((H6, W6), np.uint8)
    for m in masks:
        union[m] = 1
    return cv2.connectedComponents(union)[0] - 1


assert blobs(SCENE3) == 3 and blobs(TOUCH) == 1

# ----------------------------------------------------------------- labels.gif
SCALE = 1.5
PXX, PYY = 24, 74


def show(f, img, boxes=(), big=None):
    view = img.copy()
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(view, (x1, y1), (x2, y2), bgr(INST[k % len(INST)]), 2)
    f.image(view, PXX, PYY, W6 * SCALE, H6 * SCALE)
    if big:
        f.rect(PXX + 12, PYY + 12, PXX + 12 + f.tw(big, 20, "bold") + 24, PYY + 52, fill=WHITE, outline=INK, w=1.5, r=4)
        f.text(PXX + 24, PYY + 32, big, 20, "bold", INK, anchor="lm")


boxes3 = [box_of(m) for m in SCENE3]
STAGES = [(photo(SCENE3), (), None, "A labelled photo", ["The dataset gives a mask for every", "object -- and nothing else.", "No boxes, no counts, no yes/no."]),
          (instances(SCENE3), (), None, "Instance masks", ["SegmentationObject: which person.", "Each one has its own number:", "1, 2 and 3."]),
          (instances(SCENE3), boxes3, None, "A box from each mask", ["Detection labels: the smallest and", "largest x and y of each mask.", "masks_to_boxes does exactly this."]),
          (instances(SCENE3), boxes3, "3 people", "A count, and a yes/no", ["Counting: how many masks. Here, 3.", "Classification: is there at least one?", "person = yes."]),
          (semantic(SCENE3), (), None, "One class mask", ["SegmentationClass: which class.", "Every person pixel is 15: one mask", "for all of them together."]),
          (instances(TOUCH), [box_of(m) for m in TOUCH], "2 people", "Two people touching", ["Two instance masks, two boxes:", "the count is still right."]),
          (semantic(TOUCH), (), "1 blob", "...as a class mask", ["The same two people as one class", "mask join into a single blob.", "A semantic model cannot count them."])]
frames = []
for img, bxs, big, head, lines in STAGES:
    f = frame("One set of masks, three kinds of label")
    show(f, img, bxs, big)
    f.text(536, 96, head, 20, "bold", INK)
    lines_at(f, 536, 136, lines)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "labels.gif"), ms=2400)

# ------------------------------------------------------------------ void.png
obj = person(160, 132, 40, 90).astype(np.uint8)
k3 = np.ones((3, 3), np.uint8)
ring_obj = cv2.dilate(obj, k3, iterations=2) & ~cv2.erode(obj, k3, iterations=1)
ring_cls = cv2.dilate(obj, k3, iterations=3) & ~cv2.erode(obj, k3, iterations=2)
seg_obj = np.where(ring_obj > 0, 255, np.where(obj > 0, 1, 0)).astype(np.uint8)
seg_cls = np.where(ring_cls > 0, 255, np.where(obj > 0, 15, 0)).astype(np.uint8)
inst = seg_obj == 1
votes = np.bincount(seg_cls[inst & (seg_cls != 255)], minlength=256)
n_person, n_void = int((inst & (seg_cls == 15)).sum()), int((inst & (seg_cls == 255)).sum())
assert votes.argmax() == 15
PALETTE = {0: (0, 0, 0), 1: (0, 0, 128), 15: (128, 128, 192), 255: (192, 224, 224)}


def paint(a):
    img = np.zeros(a.shape + (3,), np.uint8)
    for v, col in PALETTE.items():
        img[a == v] = col
    return img


f = frame("VOC's void border: not a person, not background", 380)
f.image(paint(seg_obj), 24, 70, 280, 210)
f.text(164, 296, "SegmentationObject", 13.5, "monob", INK, anchor="ma")
f.text(164, 316, "1 = this person, 255 = void", 13, "serif", QUIET, anchor="ma")
f.image(paint(seg_cls), 324, 70, 280, 210)
f.text(464, 296, "SegmentationClass", 13.5, "monob", INK, anchor="ma")
f.text(464, 316, "15 = person, 255 = void", 13, "serif", QUIET, anchor="ma")
f.text(630, 90, "Which class is instance 1?", 17, "bold", INK)
f.text(630, 124, "Vote over its pixels:", 15, "serif", INK)
total = n_person + n_void
for k, (lab, n, col) in enumerate((("class 15, person", n_person, bgr(PALETTE[15])), ("255, void: skipped", n_void, bgr(PALETTE[255])))):
    y = 150 + k * 58
    f.text(630, y, lab, 13.5, "mono", INK)
    f.rect(630, y + 22, 630 + 260, y + 40, fill=FAINT)
    f.rect(630, y + 22, 630 + 260 * n / total, y + 40, fill=col, outline=RULE)
    f.text(630 + 270, y + 31, str(n), 13, "monob", INK, anchor="lm")
f.text(630, 278, "Winner: 15. The void pixels are", 15, "serif", INK)
f.text(630, 300, "left out of the vote, as", 15, "serif", INK)
f.text(630, 322, "person_instance_masks() does.", 13.5, "mono", INK)
f.text(24, 356, "The palette colours are VOC's own: person (192, 128, 128) and void (224, 224, 192), as RGB.", 14, "serif", QUIET)
f.im.save(os.path.join(OUT, "void.png"), optimize=True)

# --------------------------------------------------------------- baseline.png
rng = np.random.default_rng(0)
truth = rng.random(1000) < 0.2
model = truth.copy()
wrong = rng.random(1000) < 0.12
model[wrong] = ~model[wrong]
true_counts = rng.poisson(1.2, 500)
predicted = np.clip(true_counts + rng.integers(-1, 2, 500), 0, None)


def scores(pred):
    tp, fp = (pred & truth).sum(), (pred & ~truth).sum()
    fn, tn = (~pred & truth).sum(), (~pred & ~truth).sum()
    return [(tp + tn) / truth.size, tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0]


m_scores, lazy = scores(model), scores(np.zeros(1000, bool))
maes = [("the model", float(np.abs(predicted - true_counts).mean()), MARK),
        ("always 0", float(np.abs(true_counts).mean()), (178, 188, 195)),
        ("always the average", float(np.abs(round(true_counts.mean()) - true_counts).mean()), (178, 188, 195))]
f = frame("Beat the do-nothing answer first", 420)
f.text(24, 70, "Is there a person?  1,000 images, %d with a person" % truth.sum(), 15, "bold", INK)
for k, name in enumerate(("accuracy", "precision", "recall")):
    y = 104 + k * 84
    f.text(24, y + 14, name, 15, "serif", INK, anchor="lm")
    for j, (label, vals, col) in enumerate((("the model", m_scores, MARK), ("always \"no person\"", lazy, (178, 188, 195)))):
        yy = y + j * 26
        f.rect(130, yy, 130 + 200 * vals[k], yy + 20, fill=col)
        f.text(130 + 200 * vals[k] + 8, yy + 10, "%s  %.0f%%" % (label, vals[k] * 100), 12.5, "mono", INK, anchor="lm")
f.text(560, 70, "How many people?  mean absolute error", 15, "bold", INK)
top = max(v for _, v, _ in maes)
for k, (label, v, col) in enumerate(maes):
    y = 110 + k * 50
    f.rect(560, y, 560 + 170 * v / top, y + 26, fill=col)
    f.text(560 + 170 * v / top + 8, y + 13, "%s  %.2f" % (label, v), 12.5, "mono", INK, anchor="lm")
f.text(560, 290, "Lower is better. A counter that is", 15, "serif", INK)
f.text(560, 314, "worse than always guessing the", 15, "serif", INK)
f.text(560, 338, "average has learned nothing.", 15, "serif", INK)
f.text(24, 392, "Saying \"no person\" every time scores %d%% accuracy -- and finds nobody. Recall shows it; accuracy hides it." % round(lazy[0] * 100), 14.5, "serif", INK)
f.im.save(os.path.join(OUT, "baseline.png"), optimize=True)


# -------------------------------------------------------------------- iou.gif
def iou_xywh(a, b):
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter), inter, a[2] * a[3] + b[2] * b[3] - inter


A = (100, 90, 180, 180)
frames = []
for bx in list(range(380, 99, -20)) + list(range(100, 200, 20)):
    B = (bx, 110, 180, 180)
    v, inter, union = iou_xywh(A, B)
    f = frame("IoU: how much two boxes overlap", 440)
    f.rect(24, 70, 584, 400, fill=WHITE, outline=RULE)
    ix0, iy0 = max(A[0], B[0]), max(A[1], B[1])
    ix1, iy1 = min(A[0] + A[2], B[0] + B[2]), min(A[1] + A[3], B[1] + B[3])
    if ix1 > ix0 and iy1 > iy0:
        f.rect(24 + ix0, iy0, 24 + ix1, iy1, fill=FLAG_SOFT)
    f.rect(24 + A[0], A[1], 24 + A[0] + A[2], A[1] + A[3], outline=MARK, w=3)
    f.rect(24 + B[0], B[1], 24 + B[0] + B[2], B[1] + B[3], outline=GREEN, w=3)
    f.text(24 + A[0] + 6, A[1] + 16, "the true box", 13, "serif", MARK)
    f.text(24 + B[0] + 6, B[1] + B[3] - 12, "a prediction", 13, "serif", GREEN)
    f.text(620, 96, "overlap         %6d px" % inter, 15, "mono", INK)
    f.text(620, 124, "area covered    %6d px" % union, 15, "mono", INK)
    f.text(620, 172, "IoU = %.2f" % v, 32, "bold", INK)
    f.rect(620, 230, 920, 252, fill=FAINT)
    f.rect(620, 230, 620 + 300 * v, 252, fill=GREEN if v >= 0.5 else FLAG)
    f.line(770, 222, 770, 260, INK, 2)
    f.text(770, 266, "0.5", 12.5, "monob", INK, anchor="ma")
    f.text(620, 310, "a match" if v >= 0.5 else "not a match", 20, "bold", GREEN if v >= 0.5 else FLAG)
    f.text(620, 344, "IoU = overlap / area covered.", 14.5, "serif", QUIET)
    f.text(620, 366, "1 means the same box; 0 means apart.", 14.5, "serif", QUIET)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "iou.gif"), ms=260)

# -------------------------------------------------------------------- nms.gif
RAW = [(40, 60, 100, 180), (48, 55, 104, 176), (35, 70, 96, 170), (200, 50, 90, 190), (210, 58, 84, 182)]
SCORE = [0.92, 0.85, 0.60, 0.88, 0.70]
THR = 0.4
S2 = 1.3
scene = np.full((280, 340, 3), 236, np.uint8)
for (x, y, w, h) in (RAW[0], RAW[3]):
    cx = x + w // 2
    cv2.ellipse(scene, (cx, y + int(h * .62)), (w // 3, int(h * .38)), 0, 0, 360, (92, 84, 72), -1)
    cv2.circle(scene, (cx, y + int(h * .18)), w // 5, (92, 84, 72), -1)
order = sorted(range(len(RAW)), key=lambda i: -SCORE[i])
status, note = {}, {}
kept = []
events = [(None, "The detector's raw output: 5 boxes for 2 people.")]
events.append(("sort", "Sort them by score, most confident first."))
for i in order:
    best = max((iou_xywh(RAW[i], RAW[j])[0] for j in kept), default=0.0)
    if best <= THR:
        kept.append(i)
        events.append((i, "%.2f: overlaps nothing kept (IoU %.2f) -- keep it." % (SCORE[i], best)))
    else:
        events.append((i, "%.2f: IoU %.2f with a kept box, over %.1f -- delete it." % (SCORE[i], best, THR)))
assert sorted(kept) == [0, 3], kept
frames = []
decided = {}
for step, (i, message) in enumerate(events):
    if isinstance(i, int):
        decided[i] = i in kept
    f = frame("Non-max suppression: one box per person", 440)
    f.image(scene, 24, 70, 340 * S2, 280 * S2)
    for j, (x, y, w, h) in enumerate(RAW):
        state = decided.get(j)
        col = GREEN if state else (FLAG if state is False else (150, 160, 166))
        wdt = 3 if state else (1.2 if state is False else 1.6)
        f.rect(24 + x * S2, 70 + y * S2, 24 + (x + w) * S2, 70 + (y + h) * S2, outline=col, w=wdt)
        if state is not False:
            f.text(24 + x * S2 + 4, 70 + y * S2 - 14, "%.2f" % SCORE[j], 12, "monob", col)
    if step >= 1:
        f.text(520, 80, "by score", 14, "serif", QUIET)
        for n, j in enumerate(order):
            state = decided.get(j)
            mark = "kept" if state else ("deleted" if state is False else "")
            col = GREEN if state else (FLAG if state is False else INK)
            f.text(520, 108 + n * 28, "%.2f   %s" % (SCORE[j], mark), 15, "monob" if j == i else "mono", col)
    lines_at(f, 520, 270, textwrap.wrap(message, 40), 15, 24)
    frames.append(f)
f = frame("Non-max suppression: one box per person", 440)
f.image(scene, 24, 70, 340 * S2, 280 * S2)
for j in kept:
    x, y, w, h = RAW[j]
    f.rect(24 + x * S2, 70 + y * S2, 24 + (x + w) * S2, 70 + (y + h) * S2, outline=GREEN, w=3)
lines_at(f, 520, 110, ["2 boxes left, one per person.", "", "cv2.dnn.NMSBoxes(boxes, scores,", "    0.0, 0.4) returns the same two."], 16, 28)
frames += [f] * 3
D.save_gif(frames, os.path.join(OUT, "nms.gif"), ms=2000)
assert sorted(np.array(cv2.dnn.NMSBoxes([list(b) for b in RAW], SCORE, 0.0, THR)).flatten().tolist()) == [0, 3]

# ------------------------------------------------------- semantic_instance.gif
frames = []
for img, head, lines in ((instances(TOUCH), "Instance segmentation (YOLO26-seg)", ["One mask per person:", "2 masks, so 2 people."]),
                         (semantic(TOUCH), "Semantic segmentation (DeepLabV3)", ["One \"person\" mask for the image:", "the two join into %d blob." % blobs(TOUCH), "It cannot count them."])):
    f = frame("Two kinds of mask, and only one of them can count")
    f.image(img, PXX, PYY, W6 * SCALE, H6 * SCALE)
    f.text(536, 96, head, 19, "bold", INK)
    lines_at(f, 536, 136, lines)
    frames.append(f)
D.save_gif(frames, os.path.join(OUT, "semantic_instance.gif"), ms=2600)

# ------------------------------------------------------------------- dice.gif
yy, xx = np.mgrid[:200, :200]
target = (xx - 100) ** 2 + (yy - 100) ** 2 <= 60 ** 2
shifts = list(range(0, 75, 5))
curve = []
frames = []
for sh in shifts:
    pred = (xx - 100 - sh) ** 2 + (yy - 100) ** 2 <= 60 ** 2
    inter, union = (target & pred).sum(), (target | pred).sum()
    iou = inter / union
    dice = 2 * inter / (target.sum() + pred.sum())
    assert abs(dice - 2 * iou / (1 + iou)) < 1e-9
    curve.append((sh, iou, dice))
    view = np.full((200, 200, 3), 255, np.uint8)
    view[pred] = (200, 226, 206)
    view[target & pred] = (120, 190, 140)
    cv2.circle(view, (100, 100), 60, bgr(MARK), 2)
    f = frame("Scoring a mask: IoU and Dice", 440)
    f.image(view, 24, 70, 320, 320)
    f.text(24, 404, "blue ring: the true mask   green: the prediction, moved %d px" % sh, 13, "serif", QUIET)
    cx0, cy0, cw, chh = 420, 100, 500, 220
    f.rect(cx0, cy0, cx0 + cw, cy0 + chh, fill=WHITE, outline=RULE)
    for gv in (0.25, 0.5, 0.75):
        f.line(cx0, cy0 + chh * (1 - gv), cx0 + cw, cy0 + chh * (1 - gv), FAINT, 1)
    for idx, col, name in ((1, MARK, "IoU"), (2, GREEN, "Dice")):
        pts = [(cx0 + s / 70 * cw, cy0 + chh * (1 - c[idx])) for s, *_ in curve for c in [next(t for t in curve if t[0] == s)]]
        if len(pts) > 1:
            f.poly(pts, col, 2.5)
        f.dot(*pts[-1], 4.5, col)
        near_edge = pts[-1][0] > cx0 + cw - 90
        f.text(pts[-1][0] + (-10 if near_edge else 8), pts[-1][1] + (-14 if idx == 2 else 12),
               "%s %.2f" % (name, curve[-1][idx]), 13, "monob", col, anchor="ra" if near_edge else "la")
    f.text(cx0, cy0 + chh + 16, "0 px", 12, "mono", QUIET)
    f.text(cx0 + cw, cy0 + chh + 16, "70 px moved", 12, "mono", QUIET, anchor="ra")
    f.text(420, 370, "Dice = 2 x overlap / (area A + area B)", 14, "mono", INK)
    f.text(420, 394, "Dice = 2 x IoU / (1 + IoU): always the kinder number", 14, "mono", INK)
    frames.append(f)
frames += [frames[-1]] * 6
D.save_gif(frames, os.path.join(OUT, "dice.gif"), ms=280)

# -------------------------------------------------------------------- api.gif
NODES = [("your code", "requests.post(...)", 40), ("FastAPI app", "POST /detect", 380), ("the model", "YOLO or torch", 720)]
REQ = "POST /detect?model=yolo   file = street.jpg"
RESP = "{\"count\": 3, \"boxes\": [[35, 65, 85, 195], ...], \"scores\": [0.91, ...]}"


def api_frame(packet, label, phase, answer=False):
    f = frame("Serving: a picture goes in, JSON comes out", 420)
    for name, sub, x in NODES:
        f.rect(x, 150, x + 200, 240, fill=WHITE, outline=INK, w=1.5, r=8)
        f.text(x + 100, 182, name, 18, "bold", INK, anchor="mm")
        f.text(x + 100, 212, sub, 12.5, "mono", QUIET, anchor="mm")
    f.arrow(244, 180, 376, 180, RULE, 2, 8)
    f.arrow(584, 180, 716, 180, RULE, 2, 8)
    f.arrow(716, 214, 584, 214, RULE, 2, 8)
    f.arrow(376, 214, 244, 214, RULE, 2, 8)
    if packet is not None:
        x, y, col = packet
        f.rect(x - 22, y - 12, x + 22, y + 12, fill=col, r=5)
    f.text(40, 110, label, 14, "mono", INK)
    f.text(40, 290, phase, 16, "serif", INK)
    if answer:
        f.rect(40, 320, 920, 380, fill=(236, 243, 238), outline=GREEN, w=1.5, r=6)
        f.text(56, 350, RESP, 13.5, "mono", INK, anchor="lm")
    return f


frames = []
for t in np.linspace(0, 1, 7):
    frames.append(api_frame((244 + (376 - 244) * t, 180, MARK), REQ, "1. Send the image to an endpoint, choosing the model."))
for t in np.linspace(0, 1, 5):
    frames.append(api_frame((584 + (716 - 584) * t, 180, MARK), REQ, "2. The app decodes it and hands it to the model."))
for t in np.linspace(0, 1, 5):
    frames.append(api_frame((716 - (716 - 584) * t, 214, GREEN), REQ, "3. The model returns boxes and scores."))
for t in np.linspace(0, 1, 7):
    frames.append(api_frame((376 - (376 - 244) * t, 214, GREEN), REQ, "4. The app turns them into JSON and sends it back."))
frames += [api_frame(None, REQ, "5. Your code reads a plain dictionary.", answer=True)] * 10
D.save_gif(frames, os.path.join(OUT, "api.gif"), ms=170)

# ----------------------------------------------------------------------- deck
slides = [
    deck.title("Qafza advanced course, Computer Vision chapter 6", "One Dataset, Three Tasks, One API",
               "Classification, detection and segmentation from the same masks &mdash; then all three served behind FastAPI."),
    deck.toc("Five parts", [(1, "One dataset.", "Three kinds of label from one set of masks."),
                            (2, "Classification.", "Is there a person? And the baseline to beat."),
                            (3, "Detection.", "Boxes, IoU and non-max suppression."),
                            (4, "Segmentation.", "Semantic against instance; IoU and Dice."),
                            (5, "Serving.", "An endpoint per task.")],
             "Press a number to jump to a part. <b>d</b> draws on any slide; <b>b</b> opens a blank whiteboard."),
    deck.table(1, "Three tasks from one mask", ("from the mask", "we get"),
               [("are any pixels a person?", "a yes/no flag &mdash; <b>classification</b>"),
                ("the extent of each person's pixels", "a box, and a count &mdash; <b>detection</b>"),
                ("the pixels themselves", "the mask &mdash; <b>segmentation</b>")],
               "Nothing is labelled twice. The dataset is PASCAL VOC 2012: 1,464 training and 1,449 validation images with masks, some with people and some without."),
    deck.pic(1, "labels.gif", "A box is the smallest and largest x and y of a mask; a count is the number of masks; the flag is whether there are any at all."),
    deck.pic(1, "void.png", "VOC paints a <b>void</b> border (255) around every object. It is not person and not background, so the vote leaves it out."),
    deck.table(2, "Two models per task, one of them YOLO", ("task", "models, and how they are scored"),
               [("classification", "<b>yolo26n-cls</b> and a fine-tuned <b>ResNet18</b> &mdash; accuracy and a confusion matrix"),
                ("detection", "<b>yolo26n</b> and <b>Faster R-CNN</b> &mdash; mAP@50 and the error in the count"),
                ("segmentation", "<b>yolo26n-seg</b> and <b>DeepLabV3-MobileNetV3</b> &mdash; IoU and Dice")],
               "Training is kept to a couple of minutes a model, so the scores are modest and labelled as such."),
    deck.pic(2, "baseline.png", "Always answering &ldquo;no person&rdquo; scores %d%% accuracy and finds nobody. A model only counts if it beats doing nothing." % round(lazy[0] * 100)),
    deck.pic(3, "iou.gif", "IoU is the overlap divided by the area both boxes cover. At <b>0.5 or more</b> a predicted box counts as a match."),
    deck.pic(3, "nms.gif", "A detector fires several boxes at every person. <b>Non-max suppression</b> keeps the most confident and deletes the boxes that overlap it."),
    deck.table(3, "How detection is scored", ("metric", "what it tells you"),
               [("mAP@50", "how good the boxes are, with a match meaning IoU of at least 0.5"),
                ("count MAE", "on average, how many people off the count is"),
                ("always predict 0", "the do-nothing baseline the count must beat")]),
    deck.pic(4, "semantic_instance.gif", "YOLO-seg gives one mask per person, so it can count. DeepLabV3 gives one &ldquo;person&rdquo; mask for the image &mdash; touching people become one blob."),
    deck.pic(4, "dice.gif", "IoU and Dice both score how well two masks overlap. Dice is always the kinder of the two."),
    deck.pic(5, "api.gif", "The notebook runs one FastAPI app. You post a picture to an endpoint; it answers with JSON."),
    deck.table(5, "The endpoints", ("endpoint", "returns"),
               [("POST /classify", "<code>{person, confidence}</code>"),
                ("POST /detect", "<code>{count, boxes, scores}</code>"),
                ("POST /segment", "<code>{coverage, instances, mask_png}</code> &mdash; the mask as base64 PNG, since JSON cannot carry binary"),
                ("GET /health", "which models loaded, and on which device"),
                ("?model=yolo | torch", "every task endpoint lets you pick the model")],
               "<code>instances</code> is <code>null</code> for the semantic model: it cannot count, and saying so is better than inventing a number."),
    deck.text(5, "A note on the GPU",
              ["<code>pick_device()</code> does not trust <code>torch.cuda.is_available()</code> on its own.",
               "On a very new card that returns True for a GPU the installed PyTorch was never built for, and the failure only appears later as <i>&ldquo;no kernel image is available for execution&rdquo;</i>.",
               "So it runs one real calculation on the GPU first, and falls back to the CPU with a plain message if that fails."]),
]
deck.build(os.path.join(HERE, "chapter_6.html"), "Chapter 6, One Dataset, Three Tasks, One API", slides, parts=5)
