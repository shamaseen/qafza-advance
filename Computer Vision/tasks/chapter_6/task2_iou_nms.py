# USAGE
# python3 task2_iou_nms.py
#
# Chapter 6, task 2 - IoU and non-max suppression, by hand
# A detector fires several boxes at every object. Non-max suppression keeps the
# most confident one and deletes the rest -- using IoU to decide what "the
# rest" means. Write both, then check yourself against OpenCV.
# The worked answer is in solutions/task2_iou_nms.py.

import cv2
import numpy as np

# what a detector hands back before clean-up: several boxes per person
RAW_BOXES = [(40, 60, 100, 180), (48, 55, 104, 176), (35, 70, 96, 170),
             (200, 50, 90, 190), (210, 58, 84, 182)]
RAW_SCORES = [0.92, 0.85, 0.60, 0.88, 0.70]

# ------------------- 1. IoU -------------------
# TODO: iou(a, b) for boxes as (x, y, w, h): intersection area / union area
# TODO: check: identical boxes -> 1.0, a box shifted by half its width -> 1/3,
#       boxes that do not touch -> 0.0

# ------------------- 2. NMS -------------------
# TODO: nms(boxes, scores, threshold): go through the boxes from the highest
#       score down; keep a box only if its IoU with every box already kept is
#       at most the threshold

# ------------------- 3. On the detector's output -------------------
# TODO: run nms(RAW_BOXES, RAW_SCORES, 0.4), print what survives, and draw the
#       kept boxes thick and the suppressed ones thin

# ------------------- 4. Check against OpenCV -------------------
# TODO: on 300 random scenes, compare your result with
#       cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.4) -- it returns an array of
#       kept indices, so flatten it and sort both before comparing

# ------------------- 5. The two extremes -------------------
# TODO: how many boxes survive at threshold 0.0? And at 1.0?

cv2.destroyAllWindows()
