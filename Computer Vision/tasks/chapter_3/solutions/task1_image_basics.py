# USAGE
# python3 task1_image_basics.py                        # the course's coins photo
# python3 task1_image_basics.py --image my_photo.jpg   # any photo of your own
#
# Chapter 3, task 1 - The OpenCV toolbox, one call at a time, on the coins photo
# Practises: deck *The OpenCV Toolbox* (Computer Vision/Chapter 3/slides/chapter_3.html), slides
# "argparse lets one script run on any photo", "add_argument names a value, demands it and converts it",
# "(0, 0) is top-left: drawing takes (x, y), reading takes [y, x]", "A crop is a slice, rows first: image[y0:y1, x0:x1]",
# "Every drawing call takes points as (x, y) and colours as B, G, R", "putText places the text's bottom-left corner, not its top-left",
# "cv2.flip's number names the axis the picture turns over", "Translation is a matrix: tx across, ty down", "imutils.rotate keeps the frame and loses the corners; rotate_bound grows it",
# "A fixed (width, height) distorts the photo; keeping the aspect ratio does not", "Pick the flag by the job: nearest, linear or area", and imwrite.
# Course order: CV 1-4 -> deep learning -> CV 5-6 -> NLP -> GenAI -> Final Project. You are in CV chapter 3.
# It mirrors the session 2 scripts: argparse at the top, one window per step (press any key to go on).
# It needs a desktop window (cv2.imshow): run it on your laptop, not in Colab.
# TODOs 3-4 use coordinates of the default coins photo; with --image they cut wherever those numbers fall.
# Every TODO is followed by an assert that checks it.
# Write your code where you see YOUR_CODE, and your sentences, between quotes, where you see YOUR_TEXT.
# Run the script again after each step: it goes on until the next gap.

import argparse
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent / "output"      # pictures are saved next to this script


def course_file(name):
    """Walk up from this script's folder until the course file is found."""
    for folder in Path(__file__).resolve().parents:   # this folder, then every folder above it
        if (folder / name).exists():
            return str(folder / name)
    raise SystemExit("cannot find %s: run the script inside the course folder or pass --image" % name)


def show(title, picture):
    """One window per step; any key closes it."""
    cv2.imshow(title, picture)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ------------------- 1. Arguments ("add_argument names a value, demands it and converts it") -------------------
# >>> TODO 1: an option -i / --image, not required (default None), with a help text; store the answers in `args`
# hint: ap = argparse.ArgumentParser(), then ap.add_argument("-i", "--image", default=None, help="...")
# hint: args = vars(ap.parse_args()) turns what was typed into a dictionary
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=None, help="path to a photo (default: the course's coins.jpg)")
args = vars(ap.parse_args())                          # {"image": None} when nothing was typed
# <<<
assert "image" in args, "the option must be called --image"
path = args["image"] or course_file("Computer Vision/Chapter 4/coins.jpg")
image = cv2.imread(path)                              # rows x columns x 3, in B, G, R order
if image is None:
    raise SystemExit("could not read %s" % path)
print("using", path)

# ------------------- 2. Dimensions and one pixel ("(0, 0) is top-left: drawing takes (x, y), reading takes [y, x]") -------------------
# >>> TODO 2: unpack the shape into `h, w, c`; read the pixel at x=40, y=50 into `b, g, r`;
#             paint the top-left 30 x 30 corner of a COPY, called `corner`, red
# hint: reading is rows first: image[y, x]
# hint: corner = image.copy(); corner[0:30, 0:30] = (0, 0, 255)   (B, G, R)
(h, w, c) = image.shape                               # height (rows), width (columns), channels
(b, g, r) = image[50, 40]                             # row 50, column 40
corner = image.copy()                                 # never paint the original
corner[0:30, 0:30] = (0, 0, 255)                      # red is the LAST number in B, G, R
# <<<
print("height=%d, width=%d, channels=%d | pixel (x=40, y=50): B=%d G=%d R=%d" % (h, w, c, b, g, r))
assert corner[10, 10].tolist() == [0, 0, 255], "the corner should be pure red: (0, 0, 255)"
assert not np.array_equal(corner, image), "paint the copy, not the photo"
show("2. a red corner", corner)

# ------------------- 3. Crop one coin ("A crop is a slice, rows first: image[y0:y1, x0:x1]") -------------------
# >>> TODO 3: cut out the first coin into `coin`: rows 32 up to (not including) 76, columns 20 up to 70
# hint: a crop is a slice, rows first: image[y1:y2, x1:x2]; the end of a slice is not included
coin = image[32:76, 20:70]                            # rows 32..75, columns 20..69
# <<<
assert coin.shape[:2] == (44, 50), "44 rows tall, 50 columns wide"
show("3. one coin", cv2.resize(coin, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))

# ------------------- 4. Draw the answer on a copy ("Every drawing call takes points as (x, y) and colours as B, G, R") -------------------
# >>> TODO 4: on a copy called `annotated`: a green 2-px rectangle from (20, 32) to (70, 76), and "coin 1" above it
# hint: cv2.rectangle(picture, (x1, y1), (x2, y2), (0, 255, 0), 2) takes (x, y) points
# hint: cv2.putText(picture, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1); (x, y) is the bottom-left of the text
annotated = image.copy()
cv2.rectangle(annotated, (20, 32), (70, 76), (0, 255, 0), 2)        # drawing takes (x, y)
cv2.putText(annotated, "coin 1", (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
# <<<
assert annotated[32, 45].tolist() == [0, 255, 0], "the top edge (y=32) is green when read back as [y, x]"
show("4. annotated", annotated)

# ------------------- 5. Resize without distorting ("A fixed (width, height) distorts the photo; keeping the aspect ratio does not") -------------------
# >>> TODO 5: `resized`: the photo 200 px wide, keeping its height-to-width ratio
# hint: new height = int(h * 200 / w) (int, not round); cv2.resize takes (width, height)
resized = cv2.resize(image, (200, int(h * 200 / w)), interpolation=cv2.INTER_AREA)   # INTER_AREA for shrinking
# <<<
assert resized.shape[1] == 200 and abs(resized.shape[0] - h * 200 / w) <= 1, "200 wide, height from the ratio"
squashed = cv2.resize(image, (200, 200))              # both sides forced: the coins turn into ovals
padded = np.vstack([resized, np.full((200 - resized.shape[0], 200, 3), 255, "uint8")])[:200]   # white strip below
show("5. kept ratio | squashed", np.hstack([padded, squashed]))      # side by side, same height

# ------------------- 6. Flip, rotate, move ("cv2.flip's number names the axis the picture turns over", "imutils.rotate keeps the frame and loses the corners; rotate_bound grows it") -------------------
# >>> TODO 6: `flipped` (mirror left-right), `rotated` (45 degrees about the centre), `moved` (50 px right, 30 down)
# hint: cv2.flip(image, 1); R = cv2.getRotationMatrix2D((w // 2, h // 2), 45, 1.0); cv2.warpAffine(image, R, (w, h))
#       (the last argument is the output size, width first)
# hint: moving is a matrix too: M = np.float32([[1, 0, tx], [0, 1, ty]]) ("Translation is a matrix: tx across, ty down")
flipped = cv2.flip(image, 1)                                        # 1 = around the vertical axis
R = cv2.getRotationMatrix2D((w // 2, h // 2), 45, 1.0)              # positive angle = counter-clockwise
rotated = cv2.warpAffine(image, R, (w, h))
M = np.float32([[1, 0, 50], [0, 1, 30]])                            # tx = 50 across, ty = 30 down
moved = cv2.warpAffine(image, M, (w, h))
# <<<
assert np.array_equal(flipped, image[:, ::-1]), "a left-right flip reverses the columns"
assert np.array_equal(moved[50 + 30, 40 + 50], image[50, 40]), "pixel (x=40, y=50) lands on (x=90, y=80)"
show("6. flipped | rotated 45 | moved (50, 30)", np.hstack([flipped, rotated, moved]))

# ------------------- 7. Save (imwrite) -------------------
# >>> TODO 7: save the annotated picture as output/task1_annotated.png
# hint: OUT.mkdir(exist_ok=True), then cv2.imwrite(str(OUT / "task1_annotated.png"), annotated)
OUT.mkdir(exist_ok=True)                                            # the folder must exist first
cv2.imwrite(str(OUT / "task1_annotated.png"), annotated)            # PNG keeps every number
# <<<
assert np.array_equal(cv2.imread(str(OUT / "task1_annotated.png")), annotated), "PNG reads back identical"
print("saved", OUT / "task1_annotated.png")

# ------------------- 8. Explain -------------------
# >>> TODO 8: in `answer`, two sentences: why do the coins turn into ovals when squashed but stay round in the other?
answer = ("cv2.resize(image, (200, 200)) forces both sides, so the width shrinks more than the height and the "
          "ratio changes. Computing the height from the ratio keeps the shape, so circles stay circles.")
# <<<
print(answer)
