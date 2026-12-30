# USAGE
# python3 task2_channels_masking.py                        # the course's coins photo and OpenCV logo
# python3 task2_channels_masking.py --image my_photo.jpg   # any photo of your own
#
# Chapter 3, task 2 - Arithmetic, masks and a watermark, with chapter 3's tools only
# Practises: deck *The OpenCV Toolbox* (Computer Vision/Chapter 3/slides/chapter_3.html), slides
# "Brightening is adding: cv2.add stops at 255, NumPy starts again at 0", "The same sums typed: 255, 44 and 0",
# "and, or, xor, not combine black-and-white pictures one pixel at a time", "One use each: keep a region, join two, drop the overlap, keep the rest",
# "A mask is a stencil: white keeps, black hides",
# "Enlarging adds new pixels: interpolation decides their values", "Pick the flag by the job: nearest, linear or area".
# Course order: CV 1-4 -> deep learning -> CV 5-6 -> NLP -> GenAI -> Final Project. You are in CV chapter 3.
# (Splitting channels is chapter 2, task 3; blurring and thresholds come in chapter 4, so this task uses neither.)
# One window per step: press any key to go on. Every TODO is followed by an assert that checks it.
# It needs a desktop window (cv2.imshow): run it on your laptop, not in Colab. TODO 2 uses the default photo's coordinates.
# Write your code where you see YOUR_CODE, and your sentences, between quotes, where you see YOUR_TEXT.
# Run the script again after each step: it goes on until the next gap.

import argparse
from pathlib import Path

import cv2
import numpy as np


def course_file(name):
    """Walk up from this script's folder until the course file is found."""
    for folder in Path(__file__).resolve().parents:
        if (folder / name).exists():
            return str(folder / name)
    raise SystemExit("cannot find %s: run the script inside the course folder or pass --image/--logo" % name)


def show(title, picture):
    """One window per step; any key closes it."""
    cv2.imshow(title, picture)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=None, help="a photo (default: the course's coins.jpg)")
ap.add_argument("-l", "--logo", default=None, help="a logo on a white background (default: OpenCV_Logo.png)")
args = vars(ap.parse_args())
image = cv2.imread(args["image"] or course_file("Computer Vision/Chapter 4/coins.jpg"))
logo = cv2.imread(args["logo"] or course_file("Computer Vision/Chapter 3/session 3/images/OpenCV_Logo.png"))
if image is None or logo is None:
    raise SystemExit("could not read the photo or the logo")
(h, w) = image.shape[:2]

# ------------------- 1. Brighter: two sums, two answers ("Brightening is adding: cv2.add stops at 255, NumPy starts again at 0") -------------------
# >>> TODO 1: add 60 to every number: `cv_sum` with cv2.add, `np_sum` with NumPy's +
# hint: cv2.add(image, np.full(image.shape, 60, dtype="uint8")) stops at 255
# hint: image + np.uint8(60) wraps around past 255 (250 + 60 becomes 54)
added = np.full(image.shape, 60, dtype="uint8")       # a picture of 60s, same size
cv_sum = cv2.add(image, added)                        # saturates: 250 + 60 -> 255
np_sum = image + np.uint8(60)                         # wraps: 250 + 60 -> 54
# <<<
bright = image.astype(int) + 60 > 255                 # the pixels that overflow
assert bright.any(), "some coin pixels are above 195"
assert (cv_sum[bright] == 255).all(), "cv2.add stops at 255"
assert (np_sum[bright] < image[bright]).all(), "NumPy wraps the brightest pixels around to dark ones"
print("%d numbers overflow: cv2.add keeps them white, NumPy turns them dark" % bright.sum())
show("1. original | cv2.add | numpy +", np.hstack([image, cv_sum, np_sum]))

# ------------------- 2. A mask: spotlight one coin ("A mask is a stencil: white keeps, black hides") -------------------
# >>> TODO 2: `mask`, black with a white filled circle on the big top-right coin (centre (335, 44),
#             radius 33), then `spotlight`, the photo kept only inside it
# hint: mask = np.zeros((h, w), dtype="uint8"); cv2.circle(mask, centre, radius, 255, -1)
# hint: cv2.bitwise_and(image, image, mask=mask) keeps the pixels where the mask is white
mask = np.zeros((h, w), dtype="uint8")                # one number per pixel, all black
cv2.circle(mask, (335, 44), 33, 255, -1)              # thickness -1 fills the circle
spotlight = cv2.bitwise_and(image, image, mask=mask)  # outside the circle becomes 0
# <<<
assert mask[44, 335] == 255 and mask[0, 0] == 0, "white in the circle, black outside"
assert (spotlight[mask == 0] == 0).all() and np.array_equal(spotlight[mask > 0], image[mask > 0])
show("2. mask | spotlight", np.hstack([cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), spotlight]))

# ------------------- 3. Pixelate everything but the coin ("Pick the flag by the job: nearest, linear or area", "One use each: keep a region, join two, drop the overlap, keep the rest") -------------------
# >>> TODO 3: `blocky`, a pixelated copy (shrink to a tenth, grow back with INTER_NEAREST); `inverse`, the
#             mask with black and white swapped; `focus`, the sharp coin inside the mask on top of the blocky photo outside it
# hint: small = cv2.resize(image, (w // 10, h // 10), interpolation=cv2.INTER_AREA)
# hint: blocky = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
# hint: inverse = cv2.bitwise_not(mask); add the two bitwise_and pieces with cv2.add
small = cv2.resize(image, (w // 10, h // 10), interpolation=cv2.INTER_AREA)       # one pixel per 10 x 10 block
blocky = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)               # copies, no smoothing
inverse = cv2.bitwise_not(mask)                                                   # white outside the circle
focus = cv2.add(cv2.bitwise_and(image, image, mask=mask), cv2.bitwise_and(blocky, blocky, mask=inverse))
# <<<
assert np.array_equal(focus[mask > 0], image[mask > 0]), "the coin stays sharp"
assert np.array_equal(focus[inverse > 0], blocky[inverse > 0]), "everything else is blocky"
show("3. blocky | focus", np.hstack([blocky, focus]))

# ------------------- 4. A watermark ("and, or, xor, not combine black-and-white pictures one pixel at a time", "A mask is a stencil: white keeps, black hides") -------------------
# >>> TODO 4: `small_logo` (a quarter of the photo's width, same ratio; its size in `lw`, `lh`), `logo_mask`
#             (white where the logo is not white paper), and `marked`, a copy with only the logo pasted bottom-right
# hint: lw = w // 4, lh = int(logo.shape[0] * lw / logo.shape[1]); cv2.resize(logo, (lw, lh))
# hint: logo_mask = np.where(cv2.cvtColor(small_logo, cv2.COLOR_BGR2GRAY) < 240, 255, 0).astype("uint8")
#       (a hand-made cut; chapter 4 calls it a threshold)
# hint: in the corner: keep the photo where the mask is black, the logo where it is white, add the two
lw = w // 4
lh = int(logo.shape[0] * lw / logo.shape[1])                                      # same ratio as the file
small_logo = cv2.resize(logo, (lw, lh), interpolation=cv2.INTER_AREA)
logo_mask = np.where(cv2.cvtColor(small_logo, cv2.COLOR_BGR2GRAY) < 240, 255, 0).astype("uint8")
marked = image.copy()
corner = marked[h - lh:h, w - lw:w]                                               # a view into the copy
hole = cv2.bitwise_and(corner, corner, mask=cv2.bitwise_not(logo_mask))           # photo, logo-shaped hole
piece = cv2.bitwise_and(small_logo, small_logo, mask=logo_mask)                   # logo, no paper
marked[h - lh:h, w - lw:w] = cv2.add(hole, piece)
# <<<
paper = logo_mask == 0
assert np.array_equal(marked[h - lh:h, w - lw:w][paper], image[h - lh:h, w - lw:w][paper]), "paper stays photo"
assert np.array_equal(marked[:h - lh], image[:h - lh]), "nothing above the corner changes"
show("4. watermarked", marked)

# ------------------- 5. Explain -------------------
# >>> TODO 5: in `answer`, two sentences: why does the NumPy picture show dark spots on the brightest coins?
answer = ("A uint8 holds 0 to 255. NumPy's + wraps around past 255, so 250 + 60 becomes 54, a dark pixel; "
          "cv2.add saturates and stops at 255, which is what brightening should do.")
# <<<
print(answer)
