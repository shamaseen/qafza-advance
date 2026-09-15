# USAGE
# python3 task1_image_basics.py
# python3 task1_image_basics.py --image "../../Chapter 3/session 2/images/jp.png"
#
# Chapter 3, task 1 - Image basics (Chapter 2 + Chapter 3)
# Fill in the TODOs. The worked answer is in solutions/task1_image_basics.py.
# Remember: the origin is the top-left corner, arrays are indexed [y, x],
# and every OpenCV drawing call takes its points as (x, y).

import argparse
import os
import time
import urllib.request

import cv2
import imutils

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
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 3/session 2/images/jp.png", "fruits.jpg")
image = cv2.imread(path)
if image is None:
	raise SystemExit("could not read {}".format(path))
print("using", path)

cv2.imshow("original", image)
cv2.waitKey(0)

# ------------------- 1. Dimensions and pixels -------------------
# TODO: unpack image.shape and print height, width and channels
# TODO: print the BGR value of the pixel at (0, 0)
# TODO: on a copy, set the top-left 50x50 corner to red, then show it

# ------------------- 2. Crop the ROI -------------------
# TODO: crop y=50:250, x=100:350 and show it
#       (rows first, then columns)

# ------------------- 3. Draw on a copy -------------------
# TODO: draw a green rectangle around that same region on a copy
# TODO: put the text "ROI" just above it with cv2.putText
#       (org is the BOTTOM-left of the text, and the colour is BGR)

# ------------------- 4. Resize keeping the ratio -------------------
# TODO: resize to width 400 by hand -- work out the ratio from the original
#       width, then apply it to the height
# TODO: do the same again in one line with imutils.resize

# ------------------- 5. Flip, rotate, translate -------------------
# TODO: flip horizontally
# TODO: rotate 45 degrees around the centre (try imutils.rotate, then build
#       the matrix yourself with cv2.getRotationMatrix2D + cv2.warpAffine)
# TODO: translate 50 px right and 30 px down

# ------------------- 6. Save -------------------
# TODO: make an "output" folder and save the annotated image as
#       output/task1_annotated.png with cv2.imwrite

cv2.destroyAllWindows()

# Question: why does cv2.resize(image, (200, 200)) distort the image while
# imutils.resize(image, width=200) does not?
# Answer:
