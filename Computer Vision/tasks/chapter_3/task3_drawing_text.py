# USAGE
# python3 task3_drawing_text.py
#
# Chapter 3, task 3 - Draw a labelled scene
# Every drawing call takes points as (x, y), and putText anchors its text at
# the BOTTOM-left. Get both right and the picture proves it.
# The worked answer is in solutions/task3_drawing_text.py.

import os
import cv2
import numpy as np

H, W = 400, 600

# ------------------- 1. A white canvas -------------------
# TODO: np.full((H, W, 3), 255, dtype="uint8")

# ------------------- 2. Shapes -------------------
# TODO: a green ground line from (40, 220) to (560, 220), thickness 3
# TODO: a filled blue rectangle with corners (40, 40) and (240, 160)
# TODO: a filled red circle, centre (450, 120), radius 70
#       (thickness -1 fills a shape; remember colours are BGR)

# ------------------- 3. Labels -------------------
# TODO: write "rectangle" and "circle" just ABOVE each shape with cv2.putText
#       (org is the bottom-left of the text, so its y must be above the shape's top)

# ------------------- 4. A centred title -------------------
# TODO: cv2.getTextSize("Qafza", font, scale, thickness) -> (width, height), baseline
# TODO: centre it horizontally near the bottom: org = ((W - width) // 2, H - 40)

# ------------------- 5. The y = 0 trap -------------------
# TODO: on a copy, put some text at y = 0 and count how many pixels changed

# ------------------- 6. Check yourself -------------------
# TODO: the pixel in the middle of the rectangle should be blue. Which index
#       reads it -- canvas[100, 140] or canvas[140, 100]?
# TODO: save the scene to output/ch3_scene.png

cv2.destroyAllWindows()
