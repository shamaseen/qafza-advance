# USAGE
# python3 task2_channels_masking.py
#
# Chapter 3, task 2 - Channels, arithmetic and masking (Chapter 3)
# Fill in the TODOs. The worked answer is in solutions/task2_channels_masking.py.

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


ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=None, help="path to input image")
ap.add_argument("-l", "--logo", default=None, help="logo used as a watermark")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 3/session 3/images/elon.jpg", "fruits.jpg")
logo_path = args["logo"] or image_path("Chapter 3/session 3/images/OpenCV_Logo.png", "opencv-logo.png")
image = cv2.imread(path)
logo = cv2.imread(logo_path)
if image is None or logo is None:
	raise SystemExit("could not read {} or {}".format(path, logo_path))
(h, w) = image.shape[:2]
print("using", path, "and", logo_path)

cv2.imshow("original", image)
cv2.waitKey(0)

# ------------------- 1. Split and merge -------------------
# TODO: split into B, G, R and show each one on its own
# TODO: merge them back and check the result equals the original
#       (np.array_equal is the quickest way to be sure)

# ------------------- 2. Arithmetic -------------------
# TODO: brighten by 60 with cv2.add and a NumPy array of the same shape
# TODO: darken by 60 with cv2.subtract
# TODO: print what cv2.add(np.uint8([[200]]), np.uint8([[100]])) gives and what np.uint8(200) + 100 gives

# ------------------- 3. A circular mask -------------------
# TODO: make a black single-channel canvas the same height and width
# TODO: draw a filled white circle at the centre, radius = min(h, w) // 4
#       (the centre is passed as (x, y), so (w // 2, h // 2))

# ------------------- 4. Keep, then blur the rest -------------------
# TODO: keep only the masked region with cv2.bitwise_and(image, image, mask=mask)
# TODO: invert the mask with cv2.bitwise_not and use it to blur everything
#       except the circle, then add the two halves back together

# ------------------- 5. Watermark -------------------
# TODO: threshold the logo to get its mask
# TODO: cut the logo shape out of the bottom-right corner with bitwise_and
# TODO: add the logo pixels back in and show the result

cv2.destroyAllWindows()
