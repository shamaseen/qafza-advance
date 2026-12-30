# USAGE
# python3 task1_threshold_morphology.py
#
# Task 4.1 · One threshold fails under a lamp; an adaptive threshold and an opening give a clean mask
# You hand in: a threshold, two masks, two charts and two sentences. Time: about 40 minutes. Difficulty: ★★☆
#
# Practises: deck *The picture draws its own mask* (`Computer Vision/Chapter 4/slides/sessions_1_2.html`):
# "You do not guess T: Otsu tries every T and keeps the best split", "One T cannot suit uneven light: Otsu
# joins the corner to the coins", "adaptiveThreshold gives every pixel its own T, from its own
# neighbourhood", "blockSize sets how local the comparison is; C sets how strict", "Opening removes the
# specks the threshold left; closing fills the holes".
# Write your code where you see YOUR_CODE, and your sentences, between quotes, where you see YOUR_TEXT.
# Run the script again after each step: it goes on until the next gap. Close a window to continue.
# The worked answer is solutions/task1_threshold_morphology.py.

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


# ------------------- The coins, blurred first -------------------
# A threshold asks one yes/no question per pixel: brighter than T? Noise makes that answer flicker, so we
# blur first (the slide "Blur before you threshold: 73 specks become 5" does the same).
# Predict first (write it here). The coins are light and the table is dark. Which T would
# you pick by eye: 50, 100 or 200? ……
image = cv2.imread(course_file("Computer Vision/Chapter 4/coins.jpg"))   # the running example: 24 coins
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)                           # one number per pixel
blurred = cv2.GaussianBlur(gray, (7, 7), 0)                              # calm the noise before the cut
plt.figure(figsize=(7, 3)); plt.hist(gray.ravel(), bins=64, color="#1f5fa8")
plt.xlabel("grey level"); plt.ylabel("pixels"); plt.title("Two peaks: dark table, light coins"); plt.show()


# ------------------- Step 1 · Let Otsu choose T -------------------
# Threshold `blurred` with Otsu's method: keep the chosen threshold in `T` and the mask (coins white, table
# black) in `otsu`.
# Slide: Chapter 4 sessions 1-2, "You do not guess T: Otsu tries every T and keeps the best split"
# >>> TODO 1: Otsu's threshold and mask
# hint: cv2.threshold with THRESH_BINARY | THRESH_OTSU returns (T, mask)
T, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)   # T from the histogram
# <<<
print("Otsu picked T =", T, "| white %.0f%% of the photo" % (100 * (otsu > 0).mean()))

assert 80 < T < 130, "the valley between table and coins on this photo"
assert set(np.unique(otsu)) == {0, 255} and 0.3 < (otsu > 0).mean() < 0.55, "a mask, about 40% coin"
show([image, otsu], ["the photo", "Otsu, T = %d" % T], size=4)
print("Step 1 OK")


# ------------------- Step 2 · Put a lamp on the right: one T is no longer enough -------------------
# Step 1: Otsu picked T = 103 and called 42 % of the photo coin. `lit` is the same photo under a lamp on the
# right (the left edge gets 25% of the light). Make `otsu_lit`, Otsu's mask of it, and `adaptive`, an
# adaptive Gaussian threshold with `blockSize=71` and `C=-5`: each pixel is compared with a weighted average of
# the 71 × 71 pixels around it (blockSize; near pixels count more, as in GaussianBlur), and must beat it by
# more than 5 grey levels (C = -5) to be white. The chart compares how much of each third of the photo comes out white.
# Slide: Chapter 4 sessions 1-2, "adaptiveThreshold gives every pixel its own T, from its own
# neighbourhood", "blockSize sets how local the comparison is; C sets how strict"
lamp = np.linspace(0.25, 1.0, gray.shape[1])[None, :]                    # 25% light on the left, 100% on the right
lit = (gray * lamp).astype("uint8")                                      # the same coins, unevenly lit
lit_blurred = cv2.GaussianBlur(lit, (7, 7), 0)
# >>> TODO 2: Otsu on the lit photo, and an adaptive threshold
# hint: the same cv2.threshold call as step 1, then cv2.adaptiveThreshold(..., 71, -5)
# hint: the slides use the plain average, ADAPTIVE_THRESH_MEAN_C; the weighted one is ADAPTIVE_THRESH_GAUSSIAN_C
_, otsu_lit = cv2.threshold(lit_blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)       # one T for all
adaptive = cv2.adaptiveThreshold(lit_blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 71, -5)                                  # one T per pixel
# <<<
thirds = {"left": slice(0, 128), "middle": slice(128, 256), "right": slice(256, 384)}
white = lambda mask: [(mask[:, s] > 0).mean() for s in thirds.values()]  # white fraction per third
print("Otsu, white fraction:     ", np.round(white(otsu_lit), 2))
print("adaptive, white fraction: ", np.round(white(adaptive), 2))

o, a = white(otsu_lit), white(adaptive)
assert o[0] < 0.15 and o[2] > 0.4, "one T keeps the bright side and loses the dark side"
assert min(a) > 0.2 and max(a) < 0.45, "the adaptive mask finds coins in every third"
show([lit, otsu_lit, adaptive], ["under a lamp", "Otsu: one T", "adaptive: blockSize 71, C -5"])
fig, ax = plt.subplots(figsize=(7, 3.6)); x = np.arange(3)                  # one group of bars per third
ax.bar(x - 0.2, 100 * np.array(o), 0.4, color="#d95f02", label="Otsu (one T)")             # left bar
ax.bar(x + 0.2, 100 * np.array(a), 0.4, color="#1f5fa8", label="adaptive (T per pixel)")   # right bar
ax.set_xticks(x, ["left (dark)", "middle", "right (lit)"]); ax.set_ylabel("pixels called coin (%)")
ax.set_title("Under the lamp, one T loses the dark third; adaptive keeps all three"); ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False); plt.show()
print("Step 2 OK")


# ------------------- Step 3 · Clean the dust with an opening, and pick the kernel size -------------------
# Step 2: one T calls only 9 % of the dark third coin; the adaptive mask finds 24 %, close to the 31-36 % of
# the other thirds. `dusty` is the adaptive mask with 150 white specks of dust (1-3 px radius). For every
# size in `SIZES`, open `dusty` with an elliptical kernel of that size and add one number to each of three
# lists: `specks`, how many white blobs of 300 px or less remain; `lost`, how many coin pixels the opening
# removed; `coins_kept`, how many blobs bigger than 300 px remain (24 coins expected).
# Slide: Chapter 4 sessions 1-2, "Opening removes the specks the threshold left; closing fills the holes"
dusty = adaptive.copy()
rng = np.random.default_rng(1)                                           # the same dust every run
for _ in range(150):
    cv2.circle(dusty, (int(rng.integers(0, 384)), int(rng.integers(0, 303))), int(rng.integers(1, 4)), 255, -1)
blob_sizes = lambda mask: cv2.connectedComponentsWithStats(mask)[2][1:, 4]   # area of each white blob
SIZES = [1, 3, 5, 7, 9, 11]                                              # kernel sizes to try (pixels)
# >>> TODO 3: for each size, open the dusty mask; count the small blobs left and the coin pixels lost
# hint: inside a loop: kernel, opened, then specks.append(...) and lost.append(...)
specks, lost, coins_kept = [], [], []
for k in SIZES:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))       # a round kernel, k x k
    opened = cv2.morphologyEx(dusty, cv2.MORPH_OPEN, kernel)            # erode, then dilate back
    specks.append(int((blob_sizes(opened) <= 300).sum()))               # dust (and crumbs) still there
    lost.append(int(((adaptive > 0) & (opened == 0)).sum()))            # coin pixels the opening ate
    coins_kept.append(int((blob_sizes(opened) > 300).sum()))            # blobs big enough to be coins
# <<<
for k, s, l, c in zip(SIZES, specks, lost, coins_kept):
    print("%2d x %-2d: %3d specks left, %5d coin pixels lost, %d coins" % (k, k, s, l, c))

i7 = SIZES.index(7)
assert specks[i7] < specks[0] / 5, "7 x 7 clears most of the dust"
assert lost[-1] > 10 * lost[SIZES.index(3)], "a big kernel eats far more of the coins than a small one"
assert coins_kept[i7] == 24, "and 7 x 7 still keeps all 24 coins"
fig, ax1 = plt.subplots(figsize=(7.5, 3.8)); ax2 = ax1.twinx()            # two y axes: specks and pixels
ax1.plot(SIZES, specks, "o-", color="#1f5fa8"); ax2.plot(SIZES, lost, "s--", color="#d95f02")   # the two costs
ax1.set(xlabel="opening kernel size, k (pixels)", ylabel="specks left"); ax2.set_ylabel("coin pixels lost")
ax1.text(3.2, specks[1], "specks left", color="#1f5fa8", va="bottom"); ax2.text(8.4, lost[4], "coin pixels lost", color="#d95f02", ha="right")
ax1.set_title("7 x 7 clears most of the dust; bigger kernels start eating the coins"); plt.show()
show([dusty, cv2.morphologyEx(dusty, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))],
     ["dusty mask", "opened, 7 x 7"], size=4)
print("Step 3 OK")


# ------------------- Explain -------------------
# Step 3: without an opening 96 specks remain, after 7 × 7 only 6; the coin pixels lost grow from 105 (3 ×
# 3) to 4,801 (11 × 11), where a coin disappears.
# Why does an opening remove the dust but keep the coins, and why does a too-big kernel start eating the
# coins? Write two sentences as a string in `reflection`.
# >>> TODO 4: your two sentences
reflection = ("An opening erodes first, so any white blob smaller than the kernel vanishes, then dilates the survivors "
              "back to their size. A kernel close to a coin's size also erodes away coin edges and thin parts that "
              "dilation cannot bring back.")
# <<<
print(reflection)


# ------------------- Stretch (optional, no check) -------------------
# Skip it if you like.
# The opened mask still has black holes inside the coins (their engraving). Fill them with a closing
# (`cv2.MORPH_CLOSE`, dilate then erode) of the opened mask, then draw the outlines with the morphological
# gradient (`cv2.MORPH_GRADIENT`, 3 × 3). Which kernel size fills the holes without joining neighbouring
# coins?
# Takeaways. Blur, then threshold; Otsu picks T for even light; uneven light needs a T per pixel; opening
# removes blobs smaller than its kernel.
# Where this leads. Task 2 finds the coins' outlines instead of their regions, and counts them.
# >>> TODO 5 (stretch): fill the holes in the coins, then their outlines
k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
opened = cv2.morphologyEx(dusty, cv2.MORPH_OPEN, k7)                                 # dust gone
filled = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))   # holes gone
outlines = cv2.morphologyEx(filled, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8"))    # dilate minus erode
show([opened, filled, outlines], ["opened 7 x 7", "closed 15 x 15: holes filled", "gradient: outlines"])
# <<<
