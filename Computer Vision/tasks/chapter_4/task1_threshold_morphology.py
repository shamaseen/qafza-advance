# USAGE
# python3 task1_threshold_morphology.py
#
# Chapter 4, task 1 - Thresholding and morphology (Chapter 4, sessions 1-2)
# Fill in the TODOs. The worked answer is in solutions/task1_threshold_morphology.py.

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


def make_noise_image(path):
	"""The course ships qafza_noise.png. If it is not here, build the same idea:
	white letters on black, with small white blobs sprayed over the background.
	A 7x7 opening clears the blobs and leaves the letters alone."""
	img = np.zeros((200, 620), np.uint8)
	cv2.putText(img, "QAFZA", (40, 145), cv2.FONT_HERSHEY_SIMPLEX, 4.0, 255, 12, cv2.LINE_AA)
	rng = np.random.default_rng(7)
	for _ in range(700):
		centre = (int(rng.integers(0, 620)), int(rng.integers(0, 200)))
		cv2.circle(img, centre, int(rng.integers(1, 4)), 255, -1)
	os.makedirs(os.path.dirname(path), exist_ok=True)
	cv2.imwrite(path, img)
	return path


def noise_path():
	found = find_course_file("Chapter 4/session 1/images/qafza_noise.png")
	if found:
		return found
	cache = os.path.join(HERE, "images", "qafza_noise.png")
	return cache if os.path.exists(cache) else make_noise_image(cache)


ap = argparse.ArgumentParser()
ap.add_argument("-b", "--book", default=None, help="a page photographed under uneven light")
ap.add_argument("-n", "--noise", default=None, help="white text on black, with blobs over it")
args = vars(ap.parse_args())

book_path = args["book"] or image_path("Chapter 4/session 2/images/book.jpeg", "sudoku.png")
noise_file = args["noise"] or noise_path()
book = cv2.imread(book_path)
noise = cv2.imread(noise_file, cv2.IMREAD_GRAYSCALE)
if book is None or noise is None:
	raise SystemExit("could not read {} or {}".format(book_path, noise_file))
print("using", book_path, "and", noise_file)

# ------------------- 1. Grayscale and blur -------------------
# TODO: convert the page to grayscale and blur it with a 7x7 Gaussian

# ------------------- 2. Three ways to binarize -------------------
# TODO: simple cv2.threshold at 127
# TODO: Otsu -- pass 0 as the threshold and add cv2.THRESH_OTSU, then print
#       the value Otsu chose (it comes back as the first return value)
# TODO: cv2.adaptiveThreshold, both ADAPTIVE_THRESH_MEAN_C and _GAUSSIAN_C

# ------------------- 3. Compare -------------------
# TODO: show the four results side by side (np.hstack works if they are the
#       same height) and say which one survives the uneven lighting

# ------------------- 4. Opening removes the blobs -------------------
# TODO: run cv2.morphologyEx(..., cv2.MORPH_OPEN, kernel) at 3x3, 7x7 and 9x9
# TODO: count the leftover white pixels at each size and pick the one that
#       clears the noise without eating the letters
# TODO: compare your best result with cv2.medianBlur -- is the median filter
#       the right tool for blobs this size?

# ------------------- 5. Invert, close, outline -------------------
# TODO: invert with cv2.bitwise_not so the blobs become holes
# TODO: remove them with a closing
# TODO: finish with cv2.MORPH_GRADIENT to outline the letters

cv2.destroyAllWindows()
