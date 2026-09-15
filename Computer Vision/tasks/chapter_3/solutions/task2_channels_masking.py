# USAGE
# python3 solutions/task2_channels_masking.py --image "../../Chapter 3/session 3/images/elon.jpg"

import argparse
import os
import time
import urllib.request
import cv2
import imutils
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


ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=None,
	help="path to input image")
ap.add_argument("-l", "--logo", default=None,
	help="path to the watermark logo")
args = vars(ap.parse_args())
args["image"] = args["image"] or image_path("Chapter 3/session 3/images/elon.jpg", "fruits.jpg")
args["logo"] = args["logo"] or image_path("Chapter 3/session 3/images/OpenCV_Logo.png", "opencv-logo.png")

image = cv2.imread(args["image"])
if image is None:
	raise SystemExit("could not read {}".format(args["image"]))
(h, w) = image.shape[:2]

# ------------------- 1. Split and merge -------------------
(B, G, R) = cv2.split(image)
for name, ch in (("blue", B), ("green", G), ("red", R)):
	cv2.imshow(name, ch)
	cv2.waitKey(0)

merged = cv2.merge([B, G, R])
print("merge == original:", np.array_equal(merged, image))
assert np.array_equal(merged, image)

# ------------------- 2. Arithmetic -------------------
M = np.ones(image.shape, dtype="uint8") * 60
cv2.imshow("brighter", cv2.add(image, M))
cv2.waitKey(0)
cv2.imshow("darker", cv2.subtract(image, M))
cv2.waitKey(0)

# cv2.add saturates: 200 + 100 -> 255. NumPy wraps around: 200 + 100 -> 44.
print("cv2.add:", cv2.add(np.uint8([[200]]), np.uint8([[100]]))[0][0])
print("numpy  :", (np.uint8([200]) + np.uint8([100]))[0])

# ------------------- 3. Circular mask -------------------
radius = min(h, w) // 4
mask = np.zeros(image.shape[:2], dtype="uint8")
cv2.circle(mask, (w // 2, h // 2), radius, 255, -1)
cv2.imshow("mask", mask)
cv2.waitKey(0)

cv2.imshow("masked", cv2.bitwise_and(image, image, mask=mask))
cv2.waitKey(0)

# ------------------- 4. Blur everything but the circle -------------------
inverse = cv2.bitwise_not(mask)
blurred = cv2.GaussianBlur(image, (21, 21), 0)
focus = cv2.add(cv2.bitwise_and(image, image, mask=mask),
	cv2.bitwise_and(blurred, blurred, mask=inverse))
cv2.imshow("focus", focus)
cv2.waitKey(0)

# ------------------- 5. Logo watermark -------------------
logo = cv2.imread(args["logo"])
logo = imutils.resize(logo, width=w // 4)   # keep the logo's own aspect ratio
(lh, lw) = logo.shape[:2]

# the logo file has a white background -> anything not white is the logo itself
gray_logo = cv2.cvtColor(logo, cv2.COLOR_BGR2GRAY)
(_, logo_mask) = cv2.threshold(gray_logo, 240, 255, cv2.THRESH_BINARY_INV)
cv2.imshow("logo mask", logo_mask)
cv2.waitKey(0)

watermarked = image.copy()
corner = watermarked[h - lh:h, w - lw:w]
hole = cv2.bitwise_and(corner, corner, mask=cv2.bitwise_not(logo_mask))
piece = cv2.bitwise_and(logo, logo, mask=logo_mask)
watermarked[h - lh:h, w - lw:w] = cv2.add(hole, piece)
cv2.imshow("watermarked", watermarked)
cv2.waitKey(0)
cv2.destroyAllWindows()
