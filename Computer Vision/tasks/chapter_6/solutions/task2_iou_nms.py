# USAGE
# python3 solutions/task2_iou_nms.py
#
# Chapter 6, task 2 - IoU and non-max suppression, by hand (worked answer)

import cv2
import numpy as np

# what a detector hands back before clean-up: several boxes per person
RAW_BOXES = [(40, 60, 100, 180), (48, 55, 104, 176), (35, 70, 96, 170),
             (200, 50, 90, 190), (210, 58, 84, 182)]
RAW_SCORES = [0.92, 0.85, 0.60, 0.88, 0.70]

def iou(a, b):
    """Boxes as (x, y, w, h)."""
    inter_w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    inter_h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = inter_w * inter_h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0


def nms(boxes, scores, threshold):
    keep = []
    for i in sorted(range(len(boxes)), key=lambda i: -scores[i]):
        if all(iou(boxes[i], boxes[k]) <= threshold for k in keep):
            keep.append(i)
    return keep


# ------------------- 1. IoU -------------------
print("identical boxes:   ", iou((0, 0, 10, 10), (0, 0, 10, 10)))
print("shifted half a box:", round(iou((0, 0, 10, 10), (5, 0, 10, 10)), 4))
print("not touching:      ", iou((0, 0, 10, 10), (20, 20, 10, 10)))
assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
assert abs(iou((0, 0, 10, 10), (5, 0, 10, 10)) - 1 / 3) < 1e-9
assert iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0

# ------------------- 3. On the detector's output -------------------
kept = nms(RAW_BOXES, RAW_SCORES, 0.4)
print("\n{} raw boxes -> {} after NMS (kept indices {})".format(len(RAW_BOXES), len(kept), kept))
canvas = np.full((280, 340, 3), 255, dtype="uint8")
for i, (x, y, w, h) in enumerate(RAW_BOXES):
    colour, thick = ((0, 160, 0), 3) if i in kept else ((170, 170, 170), 1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, thick)
    cv2.putText(canvas, "{:.2f}".format(RAW_SCORES[i]), (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
cv2.imshow("green: kept    grey: suppressed", canvas)
cv2.waitKey(0)

# ------------------- 4. Check against OpenCV -------------------
rng = np.random.default_rng(3)
agree = 0
for _ in range(300):
    n = int(rng.integers(3, 15))
    boxes = [[int(rng.integers(0, 200)), int(rng.integers(0, 200)),
              int(rng.integers(20, 80)), int(rng.integers(20, 80))] for _ in range(n)]
    scores = rng.random(n).round(4).tolist()
    theirs = np.array(cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.4)).flatten().tolist()
    agree += sorted(nms(boxes, scores, 0.4)) == sorted(theirs)
print("your NMS agrees with cv2.dnn.NMSBoxes on {} of 300 random scenes".format(agree))

# ------------------- 5. The two extremes -------------------
print("threshold 0.0 keeps {} boxes, threshold 1.0 keeps {}".format(
    len(nms(RAW_BOXES, RAW_SCORES, 0.0)), len(nms(RAW_BOXES, RAW_SCORES, 1.0))))
cv2.destroyAllWindows()

assert len(kept) == 2
assert agree == 300

# At 0.0 any overlap at all counts as a duplicate, so two people standing close
# become one. At 1.0 nothing is ever a duplicate and every raw box survives.
