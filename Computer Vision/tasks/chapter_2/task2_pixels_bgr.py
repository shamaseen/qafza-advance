# USAGE
# python3 task2_pixels_bgr.py
#
# Chapter 2, task 2 - One pixel, three numbers (and the BGR trap)
# A colour pixel is three numbers. OpenCV keeps them as Blue, Green, Red --
# backwards from how everyone says it. Meet the trap on purpose.
# The worked answer is in solutions/task2_pixels_bgr.py.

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
ap.add_argument("-i", "--image", default=None, help="path to a colour image")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 3/session 3/images/OpenCV_Logo.png", "opencv-logo.png")
image = cv2.imread(path)
if image is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)

# ------------------- 1. Read one pixel -------------------
# TODO: read the pixel at x=300, y=200 and unpack it as (B, G, R)
#       (arrays are indexed [y, x])

# ------------------- 2. Three pure colours -------------------
# TODO: three 100x100 patches filled with (255, 0, 0), (0, 255, 0) and (0, 0, 255)
# TODO: write the colour you SEE on each with cv2.putText, stack them with
#       np.hstack and show the strip

# ------------------- 3. The trap -------------------
# TODO: image[:, :, ::-1] reverses the channels -- this is what a library that
#       expects RGB (matplotlib, PIL) would show. Put it next to the original.

# ------------------- 4. Mix a colour -------------------
# TODO: paint a 40x40 yellow square into a copy. Which three numbers is yellow?

# ------------------- 5. Find the reddest pixel -------------------
# TODO: np.argmax on the red channel, then np.unravel_index -> (row, column)
#       and print it as (x, y) -- mind the order

cv2.destroyAllWindows()
