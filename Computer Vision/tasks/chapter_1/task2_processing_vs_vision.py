# USAGE
# python3 task2_processing_vs_vision.py
#
# Chapter 1, task 2 - Image processing, or computer vision?
# The slides draw the line by what comes OUT. Image processing takes an image
# and gives back an image. Computer vision takes an image and gives back
# information. Do three of each, on the same photo.
# The worked answer is in solutions/task2_processing_vs_vision.py.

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
ap.add_argument("-i", "--image", default=None, help="path to a photo")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 4/session 1/images/nature.jpg", "fruits.jpg")
image = cv2.imread(path)
if image is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)
cv2.imshow("original", image)
cv2.waitKey(0)

# ------------------- 1. Image processing: an image in, an image out -------------------
# TODO: sharpen it with cv2.filter2D and the kernel [[0,-1,0],[-1,5,-1],[0,-1,0]]
# TODO: turn it grayscale
# TODO: flip it left to right
# Show all three. Every result is still a picture.

# ------------------- 2. Computer vision: an image in, information out -------------------
# TODO: is the photo mostly bright or mostly dark? (the mean of the grayscale)
# TODO: how much of it is green? (convert to HSV, cv2.inRange on hue 35-85,
#       then divide the white pixels by the total)
# TODO: where is the brightest spot? (cv2.minMaxLoc on the grayscale --
#       it hands the location back as (x, y))

# ------------------- 3. Side by side -------------------
# TODO: print a small table: operation | what came out (an image, or a number)

cv2.destroyAllWindows()

# Question: a self-driving car does both. Name one image-processing step it
# needs and one computer-vision answer it needs.
# Answer:
