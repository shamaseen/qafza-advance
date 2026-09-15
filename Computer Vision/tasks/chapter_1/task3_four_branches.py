# USAGE
# python3 task3_four_branches.py
#
# Chapter 1, task 3 - The four branches, on one photo
# Classification, detection, segmentation and tracking answer four different
# questions about the same picture. Answer all four about the coins, with
# nothing but the OpenCV you already know.
# The worked answer is in solutions/task3_four_branches.py.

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
ap.add_argument("-i", "--image", default=None, help="path to a photo of separate objects")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 4/coins.jpg", "smarties.png")
image = cv2.imread(path)
if image is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)

# You will need this twice: the outlines of the objects in an image.
# TODO: write find_objects(image) -> list of contours
#       (grayscale, GaussianBlur 11x11, Canny 30/150, dilate twice,
#        external contours, keep those above 500 px)

# ------------------- 1. Classification: WHAT is in the picture? -------------------
# TODO: one label for the whole image -- "coins" if find_objects found any,
#       otherwise "no coins". Print it.

# ------------------- 2. Detection: WHERE are they? -------------------
# TODO: a box for every object with cv2.boundingRect -> (x, y, w, h)
# TODO: draw the boxes on a copy and show it

# ------------------- 3. Segmentation: WHICH PIXELS are coin? -------------------
# TODO: a black mask with every contour filled white (cv2.drawContours, thickness -1)
# TODO: print what share of the picture is coin

# ------------------- 4. Tracking: WHERE DID EACH ONE GO? -------------------
# TODO: make a second "frame" by moving the image 25 px right and 15 px up
#       (cv2.warpAffine with [[1, 0, 25], [0, 1, -15]], filled with white)
# TODO: find the centre of every object in both frames (cv2.moments)
# TODO: match each object in frame 1 to the NEAREST centre in frame 2 and print
#       how far each one moved

cv2.destroyAllWindows()

# Question: which of the four answers could you still give if two coins touched?
# Answer:
