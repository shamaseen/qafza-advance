# USAGE
# python3 solutions/task1_masks_boxes_counts.py
#
# Chapter 6, task 1 - One mask, three labels (worked answer)

import cv2
import numpy as np

H, W = 240, 320

# each person is a filled ellipse: centre x, centre y, half-width, half-height
SCENES = {
    "empty street": [],
    "one person": [(160, 130, 30, 70)],
    "three people": [(60, 130, 25, 65), (160, 120, 28, 75), (260, 140, 24, 60)],
    "two people, touching": [(130, 130, 32, 70), (185, 130, 32, 70)],
}


def make_scene(people):
    masks = []
    for (cx, cy, half_w, half_h) in people:
        canvas = np.zeros((H, W), dtype="uint8")
        cv2.ellipse(canvas, (cx, cy), (half_w, half_h), 0, 0, 360, 255, -1)
        masks.append(canvas > 0)
    return masks


def mask_to_box(mask):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


for title, people in SCENES.items():
    masks = make_scene(people)

    has_person = len(masks) > 0
    boxes = [mask_to_box(m) for m in masks]
    count = len(masks)

    semantic = np.zeros((H, W), dtype=bool)
    for m in masks:
        semantic |= m
    blobs = cv2.connectedComponents(semantic.astype("uint8"))[0] - 1

    print("{:<22} person={!s:<5}  count={}  blobs={}  boxes={}".format(title, has_person, count, blobs, boxes))

    view = cv2.cvtColor(semantic.astype("uint8") * 255, cv2.COLOR_GRAY2BGR)
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imshow(title, view)

    for m, (x1, y1, x2, y2) in zip(masks, boxes):
        ys, xs = np.nonzero(m)
        assert (xs.min(), ys.min(), xs.max(), ys.max()) == (x1, y1, x2, y2)
    if title == "two people, touching":
        assert count == 2 and blobs == 1, "two touching masks OR together into one blob"

cv2.waitKey(0)
cv2.destroyAllWindows()

# Answer: YOLO's segmentation model predicts one mask per person, so counting is
# len(masks). DeepLabV3 predicts one "person" mask for the whole image; the
# moment two people touch, their pixels join and it cannot tell there were two.
