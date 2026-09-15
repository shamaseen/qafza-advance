# USAGE
# python3 solutions/task3_drawing_text.py
#
# Chapter 3, task 3 - Draw a labelled scene (worked answer)

import os
import cv2
import numpy as np

H, W = 400, 600
INK = (40, 40, 40)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ------------------- 1. A white canvas -------------------
canvas = np.full((H, W, 3), 255, dtype="uint8")

# ------------------- 2. Shapes -------------------
cv2.line(canvas, (40, 220), (560, 220), (0, 160, 0), 3)
cv2.rectangle(canvas, (40, 40), (240, 160), (255, 0, 0), -1)
cv2.circle(canvas, (450, 120), 70, (0, 0, 255), -1)

# ------------------- 3. Labels -------------------
cv2.putText(canvas, "rectangle", (40, 30), FONT, 0.7, INK, 2, cv2.LINE_AA)
cv2.putText(canvas, "circle", (410, 40), FONT, 0.7, INK, 2, cv2.LINE_AA)

# ------------------- 4. A centred title -------------------
title, scale, thick = "Qafza", 1.6, 3
(tw, th), baseline = cv2.getTextSize(title, FONT, scale, thick)
org = ((W - tw) // 2, H - 40)
cv2.putText(canvas, title, org, FONT, scale, INK, thick, cv2.LINE_AA)
cv2.imshow("scene", canvas)
cv2.waitKey(0)

# ------------------- 5. The y = 0 trap -------------------
trap = canvas.copy()
cv2.putText(trap, "hidden", (250, 0), FONT, 0.7, INK, 2, cv2.LINE_AA)
changed = int(np.any(trap != canvas, axis=2).sum())
print("text at y=0 changed only {} pixels -- almost all of it is above the image".format(changed))

# ------------------- 6. Check yourself -------------------
print("canvas[100, 140] =", canvas[100, 140].tolist(), "-> the rectangle, read as [y, x]")
print("canvas[120, 450] =", canvas[120, 450].tolist(), "-> the circle")

rows = canvas[org[1] - th - 5:org[1] + baseline]
cols = np.where(np.all(rows == INK, axis=2).any(axis=0))[0]
middle = (cols.min() + cols.max()) / 2
print("title ink spans x={}..{}, its middle is {:.0f}, the image middle is {}".format(cols.min(), cols.max(), middle, W // 2))

os.makedirs("output", exist_ok=True)
cv2.imwrite("output/ch3_scene.png", canvas)
cv2.destroyAllWindows()

assert canvas[100, 140].tolist() == [255, 0, 0], "rectangle centre: y=100, x=140"
assert canvas[120, 450].tolist() == [0, 0, 255], "circle centre: y=120, x=450"
assert abs(middle - W / 2) <= 6, "getTextSize should centre the title"
