# USAGE
# python3 task2_edges_coins.py
#
# Task 4.2 · Chapter 1's promise kept: every line yours, 24 coins counted
# Chapter 1 showed a finished program that prints 24. You reach the same 24 by the second way, from the edges.
# You hand in: a gradient, two edge maps, the count and a chart. Time: about 40 minutes. Difficulty: ★★☆
#
# Practises: deck *Edges, contours and the count* (`Computer Vision/Chapter 4/slides/sessions_3_4.html`):
# "Sobel is another kernel, but it subtracts: right minus left is gX", "gX and gY make the gradient, an
# arrow: length is magnitude, angle is direction", "Two thresholds decide which pixels are edges",
# "auto_canny sets both thresholds 33% either side of each image's median", "EXTERNAL keeps the 24 outer
# contours; TREE also finds the holes and the hierarchy", "Chapter 1's promise kept: 24 coins, every step
# named".
# Write your code where you see YOUR_CODE, and your sentences, between quotes, where you see YOUR_TEXT.
# Run the script again after each step: it goes on until the next gap. Close a window to continue.
# The worked answer is solutions/task2_edges_coins.py.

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


# ------------------- The coins, again -------------------
# Predict first (write it here). This pipeline makes Canny's edges thicker with `dilate`
# before it finds the contours. What happens to the count if you skip that step: more coins, fewer, or the same?
# ……
image = cv2.imread(course_file("Computer Vision/Chapter 4/coins.jpg"))   # the running example: 24 coins
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)                           # one number per pixel
blurred = cv2.GaussianBlur(gray, (7, 7), 0)                              # edges of the coin, not of its engraving
show([image, blurred], ["coins.jpg", "gray, blurred 7 x 7"], size=4)


# ------------------- Step 1 · Sobel: how strong is the change, and which way does it point? -------------------
# Compute `gx` and `gy` with `cv2.Sobel` (64-bit floats, 3 × 3), then `magnitude` = √(gx² + gy²) and
# `orientation` in degrees, folded into 0-180 (an edge has no front and back).
# Slide: Chapter 4 sessions 3-4, "gX and gY make the gradient, an arrow: length is magnitude, angle is
# direction"
# >>> TODO 1: the two Sobel answers, then magnitude and orientation
# hint: CV_64F keeps the negative changes; np.sqrt and np.arctan2 work on whole arrays
gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)                       # change across: vertical edges
gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)                       # change down: horizontal edges
magnitude = np.sqrt(gx ** 2 + gy ** 2)                                   # how strong
orientation = np.degrees(np.arctan2(gy, gx)) % 180                       # which way, 0-180 degrees
# <<<
print("strongest change %.0f | orientation %.1f..%.1f degrees" % (magnitude.max(), orientation.min(), orientation.max()))

assert np.allclose(magnitude, cv2.magnitude(gx, gy)), "the same as OpenCV's magnitude"
assert orientation.min() >= 0 and orientation.max() < 180, "folded into 0-180"
to8 = lambda a: cv2.convertScaleAbs(a, alpha=255 / np.abs(a).max())     # stretch to 0-255 to look at
show([to8(gx), to8(gy), to8(magnitude)], ["|gx|: across", "|gy|: down", "magnitude"])
print("Step 1 OK")


# ------------------- Step 2 · Canny: thin edges, with fixed and with automatic thresholds -------------------
# Step 1: the magnitude is brightest on the coin rims, and the orientation runs from 0 to 180 degrees. Make
# `fixed`, Canny with low 30 and high 150 (the deck's example), and write `auto_canny(picture, sigma=0.33)`,
# which picks both thresholds from the median brightness.
# Slide: Chapter 4 sessions 3-4, "Two thresholds decide which pixels are edges", "auto_canny sets both
# thresholds 33% either side of each image's median"
# >>> TODO 2: fixed thresholds, and thresholds from the median
# hint: cv2.Canny(blurred, 30, 150); auto_canny returns cv2.Canny(picture, lower, upper)
fixed = cv2.Canny(blurred, 30, 150)                                      # the deck's thresholds
def auto_canny(picture, sigma=0.33):
    v = np.median(picture)                                               # a typical brightness
    lower = int(max(0, (1.0 - sigma) * v))                               # a third below it
    upper = int(min(255, (1.0 + sigma) * v))                             # a third above it
    return cv2.Canny(picture, lower, upper)
# <<<
auto = auto_canny(blurred)
print("median brightness", np.median(blurred), "| edge pixels: fixed", (fixed > 0).sum(), "auto", (auto > 0).sum())

v = np.median(blurred)
assert np.array_equal(auto, cv2.Canny(blurred, int(0.67 * v), int(min(255, 1.33 * v)))), "thresholds from the median"
assert set(np.unique(fixed)) == {0, 255}, "Canny returns thin white edges on black"
show([fixed, auto], ["Canny 30 / 150", "auto_canny"], size=4)
print("Step 2 OK")


# ------------------- Step 3 · Close the outlines, find the contours, count -------------------
# Step 2: `auto_canny` took its thresholds from the median brightness, 89, and found a few more edge pixels
# than 30 / 150 (5,479; the deck gets 9,694, because it blurs less, with 5 x 5). Write `count_coins(edges, grow)`: dilate the edges `grow` times with a 3 × 3 elliptical
# kernel, find the external contours, and keep the ones of 500 px² or more. Then count with `grow` from 0 to
# 4.
# Slide: Chapter 4 sessions 3-4, "EXTERNAL keeps the 24 outer contours; TREE also finds the holes and the
# hierarchy"
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))            # a small round brush
# >>> TODO 3: dilate, find external contours, keep the big ones
# hint: return [c for c in outlines if cv2.contourArea(c) >= 500]
def count_coins(edges, grow=2):
    thick = cv2.dilate(edges, KERNEL, iterations=grow)                   # close the gaps in each ring
    outlines, _ = cv2.findContours(thick, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # outer outlines only
    return [c for c in outlines if cv2.contourArea(c) >= 500]            # an open arc has almost no area
# <<<
GROW = [0, 1, 2, 3, 4]
counts = [len(count_coins(fixed, g)) for g in GROW]
print(dict(zip(GROW, counts)))

coins = count_coins(fixed, 2)
assert len(coins) == 24, "4 rows of 6"
assert counts[0] < 24, "without dilate some rings stay open and are filtered out"
answer = image.copy()
for i, c in enumerate(coins, 1):                                       # number the coins 1..24
    x, y, w, h = cv2.boundingRect(c)                                   # the box, to place the number
    cv2.drawContours(answer, [c], -1, (0, 255, 0), 2)                  # the outline in green
    cv2.putText(answer, str(i), (x + w // 2 - 7, y + h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
show([answer], ["I found %d coins" % len(coins)], size=5.5)
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(GROW, counts, "o-", color="#1f5fa8", lw=2); ax.axhline(24, color="0.55", ls="--", lw=1)
ax.text(4, 24.5, "coins on the table: 24", ha="right", color="0.35")
ax.set(xlabel="dilate iterations", ylabel="coins counted", ylim=(0, 27), xticks=GROW,
       title="One or two dilations close every ring; more start merging coins")
ax.spines[["top", "right"]].set_visible(False); plt.show()
print("Step 3 OK")


# ------------------- Explain -------------------
# Step 3: no dilation counts 22 coins, one or two count 24, four count 20.
# Why is the count too low without `dilate`, and why can too many dilations also lower it? Write two
# sentences as a string in `reflection`.
# >>> TODO 4: your two sentences
reflection = ("Without dilate small gaps stay in the Canny rings, so findContours traces open arcs whose area is near 0 "
              "and the 500 px filter drops them. Too many dilations thicken neighbouring rings until they touch, "
              "and two coins become one outline.")
# <<<
print(reflection)


# ------------------- Stretch (optional, no check) -------------------
# Skip it if you like.
# Run `count_coins(auto_canny(...))` on the other coin photos of chapter 4: `Chapter 4/session
# 2/images/coins01.png`, `session 3/images/coins02.png` and `session 4/images/coins.png`. Count by eye.
# Where is it wrong, and which number would you change?
# Takeaways. Sobel measures change; Canny thins and joins it; contours turn closed outlines into objects.
# Where this leads. Every number here (7, 30, 150, 500, 2) was chosen by hand. Chapter 5 learns its filters
# from data instead, and chapter 6 separates coins that touch.
# >>> TODO 5 (stretch): the same counter on three more photos
for name in ["session 2/images/coins01.png", "session 3/images/coins02.png", "session 4/images/coins.png"]:
    other = cv2.imread(course_file("Computer Vision/Chapter 4/" + name), cv2.IMREAD_GRAYSCALE)
    print("%-30s %d coins" % (name, len(count_coins(auto_canny(cv2.GaussianBlur(other, (7, 7), 0))))))
# <<<
