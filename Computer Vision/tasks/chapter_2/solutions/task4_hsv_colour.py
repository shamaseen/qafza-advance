# USAGE
# python3 solutions/task4_hsv_colour.py
#
# Chapter 2, task 4 - Pick out a colour: BGR against HSV (worked answer)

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
ap.add_argument("-i", "--image", default=None, help="path to a colourful image")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 3/session 3/images/OpenCV_Logo.png", "opencv-logo.png")
image = cv2.imread(path)
if image is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)

RANGES = {"red": ((0, 120, 40), (10, 255, 255)),
          "green": ((40, 120, 40), (80, 255, 255)),
          "blue": ((100, 120, 40), (130, 255, 255))}
BGR_RED = ((0, 0, 150), (80, 80, 255))

# ------------------- 1. Three colours in HSV -------------------
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
masks = {name: cv2.inRange(hsv, lo, hi) for name, (lo, hi) in RANGES.items()}
for name, mask in masks.items():
    print("{:<5} ring: {:6d} px".format(name, int((mask > 0).sum())))
cv2.imshow("red | green | blue", np.hstack(list(masks.values())))
cv2.waitKey(0)

# ------------------- 2. The same red, in BGR -------------------
print("red with a BGR range: {} px".format(int((cv2.inRange(image, *BGR_RED) > 0).sum())))

# ------------------- 3. Turn the lights down -------------------
truth = masks["red"] > 0
share = lambda found: (found & truth).sum() / max(truth.sum(), 1)
print("\n{:<8} {:>16} {:>16}".format("light", "BGR range finds", "HSV range finds"))
kept = {}
for factor in (1.0, 0.6, 0.4, 0.25):
    dim = np.clip(image.astype(np.float64) * factor, 0, 255).astype("uint8")
    bgr_found = cv2.inRange(dim, *BGR_RED) > 0
    hsv_found = cv2.inRange(cv2.cvtColor(dim, cv2.COLOR_BGR2HSV), *RANGES["red"]) > 0
    kept[factor] = (share(bgr_found), share(hsv_found))
    print("x{:<7} {:>16.0%} {:>16.0%}".format(factor, *kept[factor]))

# ------------------- 4. Red lives at both ends -------------------
upper = cv2.inRange(hsv, (170, 120, 40), (180, 255, 255))
both = cv2.bitwise_or(masks["red"], upper)
print("\nthe 170-180 band caught {} px on this image; both bands together {} px"
      .format(int((upper > 0).sum()), int((both > 0).sum())))
cv2.destroyAllWindows()

assert kept[0.25][1] >= kept[0.25][0], "in dim light the hue range should do at least as well"

# Answer: a BGR range is a range of BRIGHTNESS -- "red above 150". Dim the
# picture and every value falls out of it. HSV puts the colour itself in one
# number, the hue, and the light in another, V. Darkening moves V and leaves the
# hue where it was, so the same hue range keeps finding the ring.
