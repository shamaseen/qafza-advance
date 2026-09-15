# USAGE
# python3 solutions/task1_threshold_morphology.py --image "../../Chapter 4/session 2/images/book.jpeg"

import argparse
import os
import time
import urllib.request
import cv2
import numpy as np

# ------------------- where the picture comes from -------------------
# The course image is found by walking up from this file, so the script runs
# from any folder. If the course folder is not there at all -- one file copied
# to another laptop, or into Colab -- it downloads a stand-in from OpenCV's own
# sample data into ./images/ next to this script instead.
HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/"


def find_course_file(course_file):
	folder = HERE
	for _ in range(6):
		candidate = os.path.join(folder, course_file)
		if os.path.exists(candidate):
			return candidate
		folder = os.path.dirname(folder)
	return None


def image_path(course_file, fallback):
	found = find_course_file(course_file)
	if found:
		return found
	cache = os.path.join(HERE, "images", fallback)
	if not os.path.exists(cache):
		os.makedirs(os.path.dirname(cache), exist_ok=True)
		print("course image not found -- downloading {} ...".format(fallback))
		for attempt in range(3):
			try:
				urllib.request.urlretrieve(SAMPLES + fallback, cache)
				break
			except Exception as exc:
				if attempt == 2:
					raise SystemExit("could not download {}: {}\n"
						"Point at any image yourself instead: --image path/to/photo.jpg".format(fallback, exc))
				time.sleep(3)
	return cache


def noise_path():
	"""qafza_noise.png from the course, or the same idea built on the spot."""
	found = find_course_file("Chapter 4/session 1/images/qafza_noise.png")
	if found:
		return found
	cache = os.path.join(HERE, "images", "qafza_noise.png")
	if not os.path.exists(cache):
		img = np.zeros((200, 620), np.uint8)
		cv2.putText(img, "QAFZA", (40, 145), cv2.FONT_HERSHEY_SIMPLEX, 4.0, 255, 12, cv2.LINE_AA)
		rng = np.random.default_rng(7)
		for _ in range(700):
			centre = (int(rng.integers(0, 620)), int(rng.integers(0, 200)))
			cv2.circle(img, centre, int(rng.integers(1, 4)), 255, -1)
		os.makedirs(os.path.dirname(cache), exist_ok=True)
		cv2.imwrite(cache, img)
	return cache


ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=None,
	help="page to binarize")
ap.add_argument("-n", "--noisy", default=None,
	help="noisy image for the morphology part")
args = vars(ap.parse_args())
args["image"] = args["image"] or image_path("Chapter 4/session 2/images/book.jpeg", "sudoku.png")
args["noisy"] = args["noisy"] or noise_path()

image = cv2.imread(args["image"])
if image is None:
	raise SystemExit("could not read {}".format(args["image"]))

# ------------------- 1. Gray + blur -------------------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (7, 7), 0)
cv2.imshow("blurred", blurred)
cv2.waitKey(0)

# ------------------- 2. Four ways to binarize -------------------
(_, simple) = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)
(T, otsu) = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
print("Otsu picked T =", T)

adaptive_mean = cv2.adaptiveThreshold(blurred, 255,
	cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 10)
adaptive_gauss = cv2.adaptiveThreshold(blurred, 255,
	cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10)

# ------------------- 3. Side by side -------------------
row1 = np.hstack([simple, otsu])
row2 = np.hstack([adaptive_mean, adaptive_gauss])
grid = np.vstack([row1, row2])
cv2.imshow("simple | otsu / adaptive mean | adaptive gaussian",
	cv2.resize(grid, None, fx=0.5, fy=0.5))
cv2.waitKey(0)

# how much of each quadrant of the page was called "text"?
(h, w) = otsu.shape
for name, mask in (("otsu", otsu), ("adaptive gauss", adaptive_gauss)):
	quads = [round(float((mask[a:a + h // 2, b:b + w // 2] > 0).mean()), 3)
		for a in (0, h // 2) for b in (0, w // 2)]
	print("{:15s} foreground per quadrant: {}".format(name, quads))

# This page is lit from the bottom-right (quadrant means 53 .. 137 in gray), so
# one global threshold cannot fit it: Otsu picks T=92 and calls ~96% of the dark
# top-left corner "text" while finding nothing at all in the bright bottom-right.
# Adaptive thresholds each neighbourhood on its own and stays at 0.5-10% per
# quadrant, which is what real text looks like.

# ------------------- 4. Removing the white blobs -------------------
# qafza_noise.png is white text on a black background with 39 white blobs added.
# The blobs are up to 49 px, so a 3x3 kernel is far too small for them.
noisy = cv2.imread(args["noisy"], cv2.IMREAD_GRAYSCALE)
if noisy is None:
	raise SystemExit("could not read {}".format(args["noisy"]))
cv2.imshow("noisy", noisy)
cv2.waitKey(0)

for size in (3, 7, 9):
	kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
	opened = cv2.morphologyEx(noisy, cv2.MORPH_OPEN, kernel)
	cv2.imshow("opening {}x{}".format(size, size), opened)
	cv2.waitKey(0)

# 7x7 is the sweet spot: it clears every blob and costs only ~77 pixels of the
# text. 3x3 leaves most of the noise (about 500 of the 632 stay), and 9x9 clears
# it too but takes 4,600 pixels of the letters with it.
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
opened = cv2.morphologyEx(noisy, cv2.MORPH_OPEN, kernel)

median = cv2.medianBlur(noisy, 7)
cv2.imshow("opening 7x7 | median 7", np.hstack([opened, median]))
cv2.waitKey(0)

# Opening wins here. The median filter is the tool for single-pixel salt and
# pepper; against solid blobs it only nibbles their borders, and a kernel large
# enough to swallow a blob also blurs the text away.

# ------------------- 5. Closing and gradient -------------------
# Nothing to close on this image: the noise sits on the background, never inside
# the letters. Invert it and the same blobs become holes, which is the case
# closing is for.
inverted = cv2.bitwise_not(noisy)
closed = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel)
cv2.imshow("inverted | closed", np.hstack([inverted, closed]))
cv2.waitKey(0)

gradient = cv2.morphologyEx(opened, cv2.MORPH_GRADIENT,
	cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
cv2.imshow("gradient (letter outlines)", gradient)
cv2.waitKey(0)
cv2.destroyAllWindows()
