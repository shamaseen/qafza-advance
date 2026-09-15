# USAGE
# python3 task2_edges_coins.py
#
# Chapter 4, task 2 - Edges and contours: count the coins (Chapter 4, sessions 3-4)
# Fill in the TODOs. The worked answer is in solutions/task2_edges_coins.py.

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
ap.add_argument("-i", "--image", default=None, help="path to the coins photo")
args = vars(ap.parse_args())

# the stand-in is OpenCV's smarties.png -- round objects on a plain background,
# so every step of this task works the same way on it. Unlike the coins, some
# sweets TOUCH, and touching ones come out as a single contour: expect a count
# below the real number there, and a few radii about twice the size of the rest.
path = args["image"] or image_path("Chapter 4/coins.jpg", "smarties.png")
image = cv2.imread(path)
if image is None:
	raise SystemExit("could not read {}".format(path))
print("using", path)

cv2.imshow("original", image)
cv2.waitKey(0)

# ------------------- 1. Grayscale and blur -------------------
# TODO: convert to grayscale and blur with a Gaussian

# ------------------- 2. Sobel -------------------
# TODO: gradient in x and in y (use cv2.CV_64F, then cv2.convertScaleAbs)
# TODO: magnitude and orientation with np.sqrt / np.arctan2, show the magnitude

# ------------------- 3. Canny -------------------
# TODO: Canny with fixed thresholds
# TODO: write auto_canny(image, sigma=0.33) that sets the two thresholds from
#       the MEDIAN of the pixel intensities, and compare the two results

# ------------------- 4. Close the outlines and find contours -------------------
# TODO: dilate the edges so each coin becomes one closed ring
# TODO: cv2.findContours with cv2.RETR_EXTERNAL
# TODO: drop every contour whose cv2.contourArea is below 500 px

# ------------------- 5. Measure each coin -------------------
# TODO: for every coin left: draw the contour, draw its centre from
#       cv2.moments, and draw cv2.minEnclosingCircle
#       (a centre is drawn as (cX, cY) -- x first)
# TODO: print each radius and write the total count on the image

cv2.destroyAllWindows()

# Question: what happens to the count if you skip the dilate step -- and what
# changes again if you also drop the area filter?
# Answer:
