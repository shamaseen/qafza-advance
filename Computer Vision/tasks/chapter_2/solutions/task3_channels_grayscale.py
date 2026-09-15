# USAGE
# python3 solutions/task3_channels_grayscale.py
#
# Chapter 2, task 3 - Channels, and why grayscale is not the average (worked answer)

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
ap.add_argument("-i", "--image", default=None, help="path to a colour photo")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 4/session 1/images/nature.jpg", "fruits.jpg")
image = cv2.imread(path)
if image is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)

# ------------------- 1. Split -------------------
b, g, r = cv2.split(image)
for name, channel in (("blue", b), ("green", g), ("red", r)):
    cv2.imshow(name + " channel", channel)
cv2.waitKey(0)

# ------------------- 2. Tint them -------------------
zeros = np.zeros(image.shape[:2], dtype="uint8")
tinted = np.hstack([cv2.merge([b, zeros, zeros]), cv2.merge([zeros, g, zeros]), cv2.merge([zeros, zeros, r])])
cv2.imshow("the same three channels, tinted", tinted)
cv2.waitKey(0)

# ------------------- 3. Grayscale, by hand -------------------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
by_hand = np.round(0.299 * r + 0.587 * g + 0.114 * b).astype(np.int16)
weighted_diff = int(np.abs(by_hand - gray).max())
print("0.299R + 0.587G + 0.114B  vs cvtColor: largest difference {}".format(weighted_diff))

# ------------------- 4. The obvious guess -------------------
average = np.round((r.astype(np.float64) + g + b) / 3).astype(np.int16)
print("(R + G + B) / 3           vs cvtColor: largest difference {}".format(int(np.abs(average - gray).max())))

# ------------------- 5. Other colour spaces -------------------
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
hue, sat, val = cv2.split(hsv)
cv2.imshow("H | S | V", np.hstack([hue, sat, val]))
cv2.imshow("L | A | B", np.hstack(cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))))
cv2.waitKey(0)
print("hue runs {}..{} -- OpenCV halves the 0..360 degrees so they fit in one byte".format(hue.min(), hue.max()))
cv2.destroyAllWindows()

assert weighted_diff <= 1, "cvtColor uses these weights; only rounding should differ"
assert hue.max() <= 179

# Answer: the weights follow the eye, not the maths. We are most sensitive to
# green and least to blue, so a plain average makes blue things look too bright
# and green things too dark.
