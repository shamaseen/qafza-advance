# USAGE
# python3 task3_drawing_text.py
#
# Chapter 3, task 3 - Draw a labelled scene: (x, y) for drawing, [y, x] for reading back
# Practises: deck *The OpenCV Toolbox* (Computer Vision/Chapter 3/slides/chapter_3.html), slides
# "(0, 0) is top-left: drawing takes (x, y), reading takes [y, x]",
# "Every drawing call takes points as (x, y) and colours as B, G, R",
# "putText places the text's bottom-left corner, not its top-left", "Eight built-in fonts, three settings, and no Arabic".
# Course order: CV 1-4 -> deep learning -> CV 5-6 -> NLP -> GenAI -> Final Project. You are in CV chapter 3.
# Needs no image. One window at the end; the picture is also saved to output/ch3_scene.png.
# Write your code where you see YOUR_CODE, and your sentences, between quotes, where you see YOUR_TEXT.
# Run the script again after each step: it goes on until the next gap.

from pathlib import Path

import cv2
import numpy as np

H, W = 400, 600
INK = (40, 40, 40)
FONT = cv2.FONT_HERSHEY_SIMPLEX
OUT = Path(__file__).resolve().parent / "output"

# ------------------- 1. A white canvas -------------------
# >>> TODO 1: `canvas`, white, 400 rows x 600 columns x 3 channels of uint8
# hint: np.full((H, W, 3), 255, dtype="uint8")
canvas = np.full((H, W, 3), 255, dtype="uint8")       # 255 in all three channels = white
# <<<
assert canvas.shape == (H, W, 3) and canvas.min() == 255

# ------------------- 2. Shapes ("Every drawing call takes points as (x, y) and colours as B, G, R") -------------------
# >>> TODO 2: a green line from (40, 220) to (560, 220), 3 px; a filled blue rectangle from (40, 40) to (240, 160);
#             a filled red circle at (450, 120), radius 70
# hint: drawing calls take (x, y); thickness -1 fills; colours are (B, G, R)
cv2.line(canvas, (40, 220), (560, 220), (0, 160, 0), 3)
cv2.rectangle(canvas, (40, 40), (240, 160), (255, 0, 0), -1)
cv2.circle(canvas, (450, 120), 70, (0, 0, 255), -1)
# <<<
assert canvas[100, 140].tolist() == [255, 0, 0], "rectangle centre: read back as [y=100, x=140]"
assert canvas[120, 450].tolist() == [0, 0, 255], "circle centre: read back as [y=120, x=450]"

# ------------------- 3. Labels ("putText places the text's bottom-left corner, not its top-left") -------------------
# >>> TODO 3: write "rectangle" above the rectangle and "circle" above the circle, scale 0.7, thickness 2
# hint: putText's (x, y) is the BOTTOM-left corner of the text, so y must sit above the shape's top edge
cv2.putText(canvas, "rectangle", (40, 30), FONT, 0.7, INK, 2, cv2.LINE_AA)
cv2.putText(canvas, "circle", (410, 40), FONT, 0.7, INK, 2, cv2.LINE_AA)
# <<<
assert (canvas[15:31, 40:160] == INK).all(axis=2).any(), "the label sits just above the rectangle"

# ------------------- 4. A centred title -------------------
# >>> TODO 4: write "Qafza" (scale 1.6, thickness 3) centred left-right, its baseline 40 px above the bottom;
#             keep the text size from getTextSize in `(tw, th), baseline`
# hint: (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness) measures the text before drawing
#       (getTextSize is new: it is not on a slide); then x = (W - tw) // 2
title, scale, thick = "Qafza", 1.6, 3
(tw, th), baseline = cv2.getTextSize(title, FONT, scale, thick)     # width and height in pixels
org = ((W - tw) // 2, H - 40)                                       # bottom-left corner of the text
cv2.putText(canvas, title, org, FONT, scale, INK, thick, cv2.LINE_AA)
# <<<
rows = canvas[H - 40 - th - 5:H - 40 + baseline]
cols = np.where(np.all(rows == INK, axis=2).any(axis=0))[0]          # columns that hold title ink
middle = (cols.min() + cols.max()) / 2
print("title ink spans x=%d..%d, its middle is %.0f, the canvas middle is %d" % (cols.min(), cols.max(), middle, W // 2))
assert abs(middle - W / 2) <= 6, "the title should be centred"

# ------------------- 5. The y = 0 trap ("putText places the text's bottom-left corner, not its top-left") -------------------
# >>> TODO 5: on a copy called `trap`, write "hidden" at (250, 0); count the pixels that changed in `changed`
# hint: np.any(trap != canvas, axis=2).sum() counts pixels where any of the 3 numbers differs
trap = canvas.copy()
cv2.putText(trap, "hidden", (250, 0), FONT, 0.7, INK, 2, cv2.LINE_AA)   # baseline at the very top
changed = int(np.any(trap != canvas, axis=2).sum())
# <<<
print("text at y=0 changed only %d pixels: almost all of it is above the picture" % changed)
assert changed < 300, "the text is drawn above row 0, so only its tail shows"

OUT.mkdir(exist_ok=True)
cv2.imwrite(str(OUT / "ch3_scene.png"), canvas)
cv2.imshow("scene", canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ------------------- 6. Explain -------------------
# >>> TODO 6: in `answer`, two sentences: why does drawing take (x, y) while reading a pixel takes [y, x]?
answer = ("A NumPy array is indexed by row first, so reading is [y, x]: row y, column x. The drawing calls follow the "
          "maths convention of a point, x across then y down, so they take (x, y).")
# <<<
print(answer)
