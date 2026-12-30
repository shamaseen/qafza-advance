# USAGE
# python3 task4_quadrants.py
#
# Task 3.4 · Rows first: four real quarters, and the swapped mistake that still fits back
# You hand in: four quarters, the four wrong pieces, and two sentences. Time: about 25 minutes. Difficulty:
# ★☆☆
#
# Practises: deck *The OpenCV Toolbox* (`Computer Vision/Chapter 3/slides/chapter_3.html`): "(0, 0) is
# top-left: drawing takes (x, y), reading takes [y, x]", "A crop is a slice, rows first: image[y0:y1,
# x0:x1]".
# Write your code where you see YOUR_CODE, and your sentences, between quotes, where you see YOUR_TEXT.
# Run the script again after each step: it goes on until the next gap. Close a window to continue.
# The worked answer is solutions/task4_quadrants.py.

import cv2                       # OpenCV: reading and changing pictures
import numpy as np               # every picture is a NumPy array
import matplotlib.pyplot as plt  # pictures and charts in a window
from pathlib import Path         # walking up the folders to find the course files


def course_file(name):
    """Walk up from this script's folder until the course file is found."""
    for folder in Path(__file__).resolve().parents:   # this folder, then every folder above it
        if (folder / name).exists():
            return str(folder / name)
    raise SystemExit("cannot find %s: keep this script inside the course folder" % name)

def show(images, titles, cols=None, size=3.3):
    """Draw OpenCV pictures side by side; colour ones are turned from BGR into RGB first."""
    cols = cols or len(images)                                     # one row unless told otherwise
    rows = -(-len(images) // cols)                                 # enough rows for every picture
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")                                             # pictures need no axes
    for ax, image, title in zip(axes.flat, images, titles):
        if image.ndim == 3:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))      # matplotlib expects R, G, B
        else:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)        # one channel: 0 black, 255 white
        ax.set_title(title, fontsize=11)
    plt.tight_layout()
    plt.show()


# ------------------- The coins photo is wider than it is tall -------------------
# That is what makes the classic slicing mistake visible. A slice is rows first: `image[y1:y2, x1:x2]`.
# Predict first (write it here). If you cut with x and y swapped, `image[0:cX, 0:cY]`, will
# Python complain? ……
image = cv2.imread(course_file("Computer Vision/Chapter 4/coins.jpg"))   # the running example
(h, w) = image.shape[:2]                                                 # rows first, then columns
print("height (rows) =", h, "| width (columns) =", w)


def restack(q):
    """Glue four pieces back together: top-left + top-right over bottom-left + bottom-right."""
    return np.vstack([np.hstack([q["top_left"], q["top_right"]]),
                      np.hstack([q["bottom_left"], q["bottom_right"]])])
show([image], ["the coins photo: wider than tall"], size=4)


# ------------------- Step 1 · Find the centre: cX is a column, cY is a row -------------------
# Set `cX` to the middle column and `cY` to the middle row, as whole numbers.
# Slide: Chapter 3, "(0, 0) is top-left: drawing takes (x, y), reading takes [y, x]"
# >>> TODO 1: the centre of the photo
# hint: x runs across the columns (width), y runs down the rows (height)
cX, cY = w // 2, h // 2                    # column 192, row 151 on the coins photo
# <<<
print("cX =", cX, "(a column) | cY =", cY, "(a row)")

assert (cX, cY) == (image.shape[1] // 2, image.shape[0] // 2), "cX from the width, cY from the height"
print("Step 1 OK")


# ------------------- Step 2 · Cut four real quarters, rows first -------------------
# Step 1: cX = 192 is a column, cY = 151 is a row. Fill the dictionary `right` with the four quarters:
# `top_left`, `top_right`, `bottom_left`, `bottom_right`.
# Slide: Chapter 3, "A crop is a slice, rows first: image[y0:y1, x0:x1]"
# >>> TODO 2: four quarters, rows first
# hint: image[rows, columns] with rows from cY and columns from cX
right = {"top_left": image[0:cY, 0:cX], "top_right": image[0:cY, cX:],
         "bottom_left": image[cY:, 0:cX], "bottom_right": image[cY:, cX:]}    # each cut at row cY, column cX
# <<<
for name, piece in right.items():
    print("%-13s %d rows x %d columns" % (name, piece.shape[0], piece.shape[1]))

assert np.array_equal(restack(right), image), "the four quarters glue back into the photo"
sizes = [piece.shape[:2] for piece in right.values()]
assert max(s[0] for s in sizes) - min(s[0] for s in sizes) <= 1, "quarters differ by one row at most"
assert max(s[1] for s in sizes) - min(s[1] for s in sizes) <= 1, "and by one column at most"
show(list(right.values()), list(right), cols=2, size=3)
print("Step 2 OK")


# ------------------- Step 3 · Make the mistake on purpose: x and y swapped -------------------
# Step 2: the four quarters are 151 or 152 rows by 192 columns, and they glue back into the photo. Fill
# `wrong` with the same four names, but cut rows at `cX` and columns at `cY`. Then count the different piece
# sizes into `n_sizes`.
# Slide: Chapter 3, "A crop is a slice, rows first: image[y0:y1, x0:x1]"
# >>> TODO 3: the swapped cuts, and how many different sizes they give
# hint: rows cut at cX, columns cut at cY: the exact mistake
wrong = {"top_left": image[0:cX, 0:cY], "top_right": image[0:cX, cY:],
         "bottom_left": image[cX:, 0:cY], "bottom_right": image[cX:, cY:]}    # rows at 192, columns at 151
n_sizes = len({piece.shape[:2] for piece in wrong.values()})              # one size would mean quarters
# <<<
for name, piece in wrong.items():
    print("%-13s %d rows x %d columns" % (name, piece.shape[0], piece.shape[1]))

assert n_sizes == 4, "on a photo wider than tall, the swapped cuts give four different sizes"
assert np.array_equal(restack(wrong), image), "and yet they still glue back into the photo"
fig, axes = plt.subplots(2, 4, figsize=(13, 5.5))
for col, name in enumerate(right):
    for row, (pieces, label) in enumerate(((right, "right"), (wrong, "swapped"))):
        piece = pieces[name]                                                    # top row right, bottom row swapped
        axes[row, col].imshow(cv2.cvtColor(piece, cv2.COLOR_BGR2RGB), extent=(0, piece.shape[1], piece.shape[0], 0))
        axes[row, col].set(xlim=(0, 233), ylim=(192, 0),                        # the same scale in every panel
                           title="%s, %s: %d x %d" % (label, name, *piece.shape[:2]))
        axes[row, col].axis("off")
fig.suptitle("Same scale: real quarters are all alike; swapped pieces come in four sizes")
plt.tight_layout(); plt.show()
print("Step 3 OK")


# ------------------- Explain -------------------
# Step 3: the swapped pieces are 192 × 151, 192 × 233, 111 × 151 and 111 × 233.
# Python did not complain, and the wrong pieces glued back perfectly. How could you notice the mistake, and
# why does it hide on a square photo? Write two sentences as a string in `reflection`.
# >>> TODO 4: your two sentences
reflection = ("Any cuts glue back into the picture, so the only sign is the piece sizes: real quarters are all the "
              "same size, swapped ones are not. On a square photo cX equals cY, so the swapped slices are the right ones.")
# <<<
print(reflection)


# ------------------- Stretch (optional, no check) -------------------
# Skip it if you like.
# Crop the photo to a square, `image[:, :h]`, and repeat steps 2 and 3. Are `right` and `wrong` now equal?
# Takeaways. Slicing is rows first; drawing is (x, y). Test slicing code on a photo that is not square.
# Where this leads. Chapter 4 makes masks from the picture itself instead of cutting by hand.
# >>> TODO 5 (stretch): on a square crop the mistake disappears
square = image[:, :h]                                        # 303 x 303: as tall as wide
sX, sY = square.shape[1] // 2, square.shape[0] // 2          # the centre column and row
print("cX == cY:", sX == sY)
print("right top-left == swapped top-left:", np.array_equal(square[0:sY, 0:sX], square[0:sX, 0:sY]))
# <<<
