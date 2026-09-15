# USAGE
# python3 task4_quadrants.py
#
# Chapter 3, task 4 - Four quarters, sliced the right way round
# cX is a column and cY is a row, and slicing wants rows first. Cut the logo
# into four real quarters, prove they are right, then make the classic mistake
# on purpose and see why it is so easy to miss.
# The worked answer is in solutions/task4_quadrants.py.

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
ap.add_argument("-i", "--image", default=None, help="path to an image that is not square")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 3/session 3/images/OpenCV_Logo.png", "opencv-logo.png")
image = cv2.imread(path)
if image is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)

# ------------------- 1. The centre -------------------
# TODO: (h, w) = image.shape[:2], then cX, cY = w // 2, h // 2

# ------------------- 2. Four quarters -------------------
# TODO: top_left = image[0:cY, 0:cX] -- and the other three the same way
# TODO: print each one's shape and show it

# ------------------- 3. Prove it -------------------
# TODO: np.hstack the two top quarters, np.hstack the two bottom ones,
#       np.vstack the two rows, and check np.array_equal with the original
# TODO: a true quarter split gives four pieces of (nearly) the same size -- check it

# ------------------- 4. The mistake -------------------
# TODO: slice again with x and y swapped: image[0:cX, 0:cY] and so on
# TODO: print the four shapes. How many different sizes are there?
# TODO: stack THOSE back together too. Does the original come back?

cv2.destroyAllWindows()

# Question: the wrong slices still stack back into the original picture. So
# what, exactly, is wrong with them?
# Answer:
