# USAGE
# python3 task3_channels_grayscale.py
#
# Chapter 2, task 3 - Channels, and why grayscale is not the average
# A colour image is three grayscale images stacked. Pull them apart, then
# find out what cv2.cvtColor really does when it makes a picture gray.
# The worked answer is in solutions/task3_channels_grayscale.py.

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
# TODO: cv2.split into B, G, R and show each -- every one is a grayscale picture

# ------------------- 2. Tint them -------------------
# TODO: show each channel in its own colour: cv2.merge it with two black channels

# ------------------- 3. Grayscale, by hand -------------------
# TODO: gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# TODO: now make it yourself: 0.299 * R + 0.587 * G + 0.114 * B, rounded
# TODO: print the largest difference between the two

# ------------------- 4. The obvious guess -------------------
# TODO: try (R + G + B) / 3 instead and print its largest difference

# ------------------- 5. Other colour spaces -------------------
# TODO: convert to HSV and to LAB, split each and show the three channels side by side
# TODO: print the smallest and largest hue -- what is the largest it can be?

cv2.destroyAllWindows()

# Question: why does green get 0.587 of the vote and blue only 0.114?
# Answer:
