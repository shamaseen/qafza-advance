# USAGE
# python3 task2_convolution_by_hand.py
#
# Chapter 5, task 2 - A convolution, by hand
# A Conv2D layer is one small loop. Write it with NumPy, prove it matches
# OpenCV to the last decimal, and check the output-size rule from the slides.
# The worked answer is in solutions/task2_convolution_by_hand.py.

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
ap.add_argument("-i", "--image", default=None, help="a photo to find edges in")
args = vars(ap.parse_args())

# ------------------- 1. Write it -------------------
# TODO: conv2d(x, kernel, stride=1, padding="valid"):
#       - "same" pads kernel_size // 2 zeros on every side first (np.pad)
#       - out_h = (padded height - kernel height) // stride + 1, same for width
#       - every output cell is (window * kernel).sum()

# ------------------- 2. Check it against OpenCV -------------------
rng = np.random.default_rng(1)
x = rng.integers(0, 256, (37, 41)).astype(np.float64)
k = rng.normal(size=(3, 3))
# TODO: conv2d(x, k, padding="same") must equal
#       cv2.filter2D(x, -1, k, borderType=cv2.BORDER_CONSTANT) -- print the largest difference

# ------------------- 3. The output-size rule -------------------
# TODO: for padding "valid" and "same", strides 1 and 2, print your output shape next to
#       valid: (in - kernel) // stride + 1        same: ceil(in / stride)

# ------------------- 4. On a real photo -------------------
path = args["image"] or image_path("Chapter 4/coins.jpg", "smarties.png")
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)
# TODO: shrink it to 200 px wide (your loop is slow), then run the Sobel kernels
#       [[-1,0,1],[-2,0,2],[-1,0,1]] and its transpose through YOUR conv2d, and show them

# ------------------- 5. Why the library exists -------------------
# TODO: time your loop against cv2.filter2D with time.perf_counter()

cv2.destroyAllWindows()

# Question: a textbook convolution flips the kernel first; cv2.filter2D and
# Conv2D do not. Does it matter for a layer that LEARNS its kernel?
# Answer:
