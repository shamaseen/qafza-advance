# USAGE
# python3 task3_blur_noise.py
#
# Task 4.3 · Match the blur to the noise: the median wins on salt and pepper, the Gaussian blur on Gaussian noise
# PSNR (peak signal-to-noise ratio) is new: it compares a picture with the clean original in decibels.
# Higher is closer; every +6 dB roughly halves the error. `cv2.PSNR(a, b)` computes it.
# You hand in: five filters, a PSNR table, one chart and two sentences. Time: about 35 minutes. Difficulty:
# ★★☆
#
# Practises: deck *The picture draws its own mask* (`Computer Vision/Chapter 4/slides/sessions_1_2.html`):
# "A blur slides a kernel over the picture and replaces each pixel by the average", "GaussianBlur is a
# weighted average: close neighbours count more", "A Gaussian blur smears salt-and-pepper noise; the median
# removes it", "bilateralFilter gives weight only to near and similar pixels", "Four blurs, the same photo:
# pick by the noise you have".
# Write your code where you see YOUR_CODE, and your sentences, between quotes, where you see YOUR_TEXT.
# Run the script again after each step: it goes on until the next gap. Close a window to continue.
# The worked answer is solutions/task3_blur_noise.py.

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


# ------------------- Two kinds of noise on the coins -------------------
# Salt and pepper: 10% of the pixels are wrong, completely (0 or 255). Gaussian noise: every pixel is a
# little wrong. The noise is made for you; making noise is not part of the chapter.
# Predict first (write it here). Which blur cleans the specks best, and which the Gaussian
# noise? ……
image = cv2.imread(course_file("Computer Vision/Chapter 4/coins.jpg"))   # the running example: 24 coins
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)                           # one number per pixel
rng = np.random.default_rng(0)                                           # the same noise every run
dice = rng.random(gray.shape)                                            # one random number per pixel
specks = gray.copy(); specks[dice < 0.05] = 0; specks[dice > 0.95] = 255 # salt and pepper
gauss = np.clip(gray + rng.normal(0, 20, gray.shape), 0, 255).astype("uint8")   # Gaussian, sigma 20
NOISY = {"salt and pepper": specks, "Gaussian noise": gauss}
show([gray, specks, gauss], ["clean", "salt and pepper", "Gaussian noise"])


# ------------------- Step 1 · Five filters, one dictionary -------------------
# Fill the dictionary `FILTERS` with five functions, each taking a gray picture and returning the filtered
# one. The keys must be exactly `blur 5x5`, `Gaussian 5x5`, `median 3`, `median 5` and `bilateral 9`. In
# `cv2.bilateralFilter(im, 9, 75, 75)`, 9 is the kernel and the two 75s say how different in brightness and
# how far away a neighbour may be and still count; leave them.
# Slide: Chapter 4 sessions 1-2, "Four blurs, the same photo: pick by the noise you have"
# >>> TODO 1: the five filters of the blur slides
# hint: a dictionary of lambda functions, one call each
FILTERS = {
    "blur 5x5": lambda im: cv2.blur(im, (5, 5)),                         # plain average
    "Gaussian 5x5": lambda im: cv2.GaussianBlur(im, (5, 5), 0),          # weighted average
    "median 3": lambda im: cv2.medianBlur(im, 3),                        # middle value of 3 x 3
    "median 5": lambda im: cv2.medianBlur(im, 5),                        # middle value of 5 x 5
    "bilateral 9": lambda im: cv2.bilateralFilter(im, 9, 75, 75),        # average that respects edges
}
# <<<
print(list(FILTERS))

assert len(FILTERS) == 5
assert all(f(gauss).shape == gray.shape and f(gauss).dtype == np.uint8 for f in FILTERS.values())
print("Step 1 OK")


# ------------------- Step 2 · Score every filter on every noise -------------------
# Step 1: five filters, each giving back a picture of the same size. Fill `scores[noise][filter]` with the
# PSNR between the clean `gray` and the filtered noisy picture.
# Slide: Chapter 4 sessions 1-2, "A Gaussian blur smears salt-and-pepper noise; the median removes it",
# "Four blurs, the same photo: pick by the noise you have"
# >>> TODO 2: PSNR of every filter on every noise
# hint: scores = {noise: {name: cv2.PSNR(gray, f(noisy)) for ...} for ...}
scores = {noise: {name: cv2.PSNR(gray, f(noisy)) for name, f in FILTERS.items()}   # dB, higher is better
          for noise, noisy in NOISY.items()}
# <<<
for noise, row in scores.items():
    print("%-16s no filter %5.1f dB | " % (noise, cv2.PSNR(gray, NOISY[noise]))
          + " | ".join("%s %.1f" % kv for kv in sorted(row.items(), key=lambda kv: -kv[1])))

best = {noise: max(row, key=row.get) for noise, row in scores.items()}
assert best["salt and pepper"].startswith("median"), "a median wins on salt and pepper"
same = lambda noise: scores[noise]["median 5"] - scores[noise]["Gaussian 5x5"]    # same 5 x 5 kernel
assert same("salt and pepper") > 2, "with the same kernel, the median beats the Gaussian by over 2 dB on specks"
assert same("Gaussian noise") < 0, "and loses to it on Gaussian noise"
assert not best["Gaussian noise"].startswith("median"), "no median wins on Gaussian noise"
fig, ax = plt.subplots(figsize=(8, 3.8)); names = list(FILTERS); y = np.arange(len(names))
for i, (noise, colour) in enumerate(zip(scores, ("#d95f02", "#1f5fa8"))):   # one bar per filter and noise
    ax.barh(y + (0.2 if i == 0 else -0.2), [scores[noise][n] for n in names], 0.4, color=colour, label=noise)
ax.set_yticks(y, names); ax.set_xlabel("PSNR against the clean photo (dB, higher is better)")
ax.set_xlim(15, None); ax.legend(frameon=False, loc="lower right")
ax.set_title("Same 5 x 5 kernel: the median beats the Gaussian on salt and pepper, loses on Gaussian noise")
ax.spines[["top", "right"]].set_visible(False); plt.show()
pictures, titles = [], []
for noise, noisy in NOISY.items():                                       # one row of pictures per noise
    worst = min(scores[noise], key=scores[noise].get)                     # the lowest PSNR
    pictures += [noisy, FILTERS[best[noise]](noisy), FILTERS[worst](noisy)]
    titles += [noise, "best: " + best[noise], "worst: " + worst]         # noisy | best | worst
show(pictures, titles, cols=3)
print("Step 2 OK")


# ------------------- Explain -------------------
# Step 2: on specks the median 3 scores 27.7 dB against 22.9 for the Gaussian; on Gaussian noise the
# Gaussian 5x5 (25.9) beats the median 5 (25.2) and the bilateral wins (26.4).
# Why does a median beat every average on salt and pepper, but not on Gaussian noise? Write two sentences as
# a string in `reflection`.
# >>> TODO 3: your two sentences
reflection = ("Salt and pepper is a few pixels that are completely wrong: an average smears each one into its "
              "neighbours, while the median ignores it because a 0 or 255 is never the middle value. Gaussian noise makes every "
              "pixel a little wrong, and averaging many slightly wrong values is exactly what cancels it.")
# <<<
print(reflection)


# ------------------- Stretch (optional, no check) -------------------
# Skip it if you like.
# Make the Gaussian noise stronger and weaker (sigma 10, 20, 40) and draw the PSNR of `Gaussian 5x5` and
# `median 3` against sigma. Does the winner change?
# Where this leads. Every blur here is a fixed kernel of weights you chose. Chapter 5's convolution layers
# slide the same kind of kernel, but learn the weights from data.
# >>> TODO 4 (stretch): the two filters against the noise strength
sigmas = [10, 20, 40]
for name in ("Gaussian 5x5", "median 3"):
    values = [cv2.PSNR(gray, FILTERS[name](np.clip(gray + rng.normal(0, s, gray.shape), 0, 255).astype("uint8")))
              for s in sigmas]
    plt.plot(sigmas, values, "o-", label=name)
plt.xlabel("noise strength, sigma (grey levels)"); plt.ylabel("PSNR (dB)"); plt.legend(); plt.show()
# <<<
