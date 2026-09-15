# USAGE
# python3 task3_blur_noise.py
#
# Chapter 4, task 3 - Pick the blur for the noise
# There is no best blur, only the right one for the noise in front of you.
# Add two kinds of noise to a clean photo, try five filters on each, and let
# a number -- PSNR -- decide.
# The worked answer is in solutions/task3_blur_noise.py.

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
ap.add_argument("-i", "--image", default=None, help="path to a clean photo")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 4/session 1/images/car.png", "fruits.jpg")
clean = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if clean is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)
rng = np.random.default_rng(0)      # a fixed seed, so everyone gets the same noise

# ------------------- 1. Two kinds of noise -------------------
# TODO: salt and pepper -- set 5% of pixels to 0 and another 5% to 255
#       (rng.random(clean.shape) gives one random number per pixel)
# TODO: gaussian -- add rng.normal(0, 20, clean.shape), clip to 0..255, back to uint8

# ------------------- 2. Five filters -------------------
# TODO: cv2.blur 5x5, cv2.GaussianBlur 5x5, cv2.medianBlur 3, cv2.medianBlur 5,
#       and cv2.bilateralFilter(im, 9, 75, 75)

# ------------------- 3. Score them -------------------
# TODO: cv2.PSNR(clean, filtered) for every filter on every noise -- higher is better
# TODO: print a table for each noise, best first

# ------------------- 4. Look -------------------
# TODO: for each noise, show noisy | best | worst side by side

cv2.destroyAllWindows()

# Question: the median filter wins on one noise and loses on the other. Why?
# Answer:
