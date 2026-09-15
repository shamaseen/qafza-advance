# USAGE
# python3 task1_masks_boxes_counts.py
#
# Chapter 6, task 1 - One mask, three labels
# Chapter 6 builds classification, detection and segmentation labels out of a
# single set of instance masks. Do the same on scenes you draw yourself.
# The worked answer is in solutions/task1_masks_boxes_counts.py.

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

# ------------------- 1. Instance masks -------------------
# TODO: make_scene(people) -> a list of boolean masks, one per person
#       (draw each ellipse on its OWN black canvas with cv2.ellipse, thickness -1)

# ------------------- 2. Three labels from the masks -------------------
# TODO: classification -- is there anybody at all?
# TODO: detection -- mask_to_box(mask) -> (x1, y1, x2, y2) from np.nonzero,
#       with x2 and y2 inclusive, the way torchvision's masks_to_boxes does it
# TODO: counting -- how many people?

# ------------------- 3. Segmentation without instances -------------------
# TODO: OR all the masks together into one "person" mask
# TODO: count its blobs with cv2.connectedComponents (subtract 1 for the background)

# ------------------- 4. Print and draw -------------------
# TODO: for every scene print person / count / boxes / blobs, and show the
#       semantic mask with the boxes drawn on it

cv2.destroyAllWindows()

# Question: in "two people, touching", the count is 2 but the blob count is 1.
# Which of Chapter 6's segmentation models can count people, and which cannot?
# Answer:
