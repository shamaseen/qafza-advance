# USAGE
# python3 task4_hsv_colour.py
#
# Chapter 2, task 4 - Pick out a colour: a BGR range against an HSV range
# Isolate each ring of the OpenCV logo, then turn the lights down and see which
# colour space still finds them.
# The worked answer is in solutions/task4_hsv_colour.py.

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

# ------------------- 1. Three colours in HSV -------------------
# TODO: convert to HSV, then cv2.inRange for
#       red   (0, 120, 40)  -> (10, 255, 255)
#       green (40, 120, 40) -> (80, 255, 255)
#       blue  (100, 120, 40) -> (130, 255, 255)
# TODO: print how many pixels each mask caught and show the three masks

# ------------------- 2. The same red, in BGR -------------------
# TODO: cv2.inRange(image, (0, 0, 150), (80, 80, 255)) and print its count

# ------------------- 3. Turn the lights down -------------------
# TODO: multiply the image by 0.6, 0.4 and 0.25 (np.clip, then back to uint8)
# TODO: run BOTH red masks on each darker copy and print what share of the
#       original red ring each one still finds

# ------------------- 4. Red lives at both ends -------------------
# TODO: hue wraps around, so red also sits at 170-180. Catch that band too,
#       combine the two masks with cv2.bitwise_or, and print what it added here

cv2.destroyAllWindows()

# Question: why does the BGR range stop working in the dark while the hue range does not?
# Answer:
