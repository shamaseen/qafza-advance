# USAGE
# python3 solutions/task2_processing_vs_vision.py
#
# Chapter 1, task 2 - Image processing, or computer vision? (worked answer)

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

# ------------------- 1. Image processing: an image in, an image out -------------------
kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
processed = {
    "sharpened": cv2.filter2D(image, -1, kernel),
    "grayscale": cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
    "flipped": cv2.flip(image, 1),
}
for name, out in processed.items():
    cv2.imshow(name, out)
cv2.waitKey(0)

# ------------------- 2. Computer vision: an image in, information out -------------------
gray = processed["grayscale"]
brightness = float(gray.mean())
green = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (35, 60, 40), (85, 255, 255))
green_share = float((green > 0).mean())
_, _, _, brightest = cv2.minMaxLoc(gray)

answers = {
    "mean brightness": "{:.0f} of 255 -> {}".format(brightness, "mostly bright" if brightness > 127 else "mostly dark"),
    "green share": "{:.0%} of the pixels".format(green_share),
    "brightest spot": "at (x={}, y={})".format(*brightest),
}

# ------------------- 3. Side by side -------------------
print()
print("{:<18} {}".format("operation", "what came out"))
print("-" * 60)
for name, out in processed.items():
    print("{:<18} an image, {}".format(name, " x ".join(str(s) for s in out.shape)))
for name, text in answers.items():
    print("{:<18} information: {}".format(name, text))
cv2.destroyAllWindows()

assert all(out.shape[:2] == image.shape[:2] for out in processed.values())

# Answer: it has to process -- correct the lens, cope with night-time light,
# smooth away sensor noise -- before it can understand: is that a pedestrian,
# how far is the car ahead, which lane am I in. Processing prepares; vision decides.
