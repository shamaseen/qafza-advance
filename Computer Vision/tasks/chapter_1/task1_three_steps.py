# USAGE
# python3 task1_three_steps.py
# python3 task1_three_steps.py --camera        # use your webcam instead
#
# Chapter 1, task 1 - Acquire, process, understand
# Every computer vision program is the same three steps. Write each one here,
# on the coins photo, and finish with the computer telling you what it sees.
# The worked answer is in solutions/task1_three_steps.py.

import argparse
import os
import time
import urllib.request

import cv2
import imutils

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
ap.add_argument("-c", "--camera", action="store_true", help="grab one frame from the webcam instead")
args = vars(ap.parse_args())

# ------------------- 1. Acquire -------------------
# TODO: if --camera was given, open cv2.VideoCapture(0), read one frame and
#       release the camera. If there is no webcam, fall back to the photo below.
path = args["image"] or image_path("Chapter 4/coins.jpg", "smarties.png")
image = cv2.imread(path)
if image is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)
# TODO: print the shape -- that is everything the camera "acquired": numbers

cv2.imshow("1. acquired", image)
cv2.waitKey(0)

# ------------------- 2. Process -------------------
# TODO: convert to grayscale
# TODO: blur with cv2.GaussianBlur so small texture stops looking like edges
# TODO: find the edges with cv2.Canny, then cv2.dilate them so each outline closes

# ------------------- 3. Understand -------------------
# TODO: cv2.findContours on the edges (cv2.RETR_EXTERNAL), then imutils.grab_contours
# TODO: keep only the contours whose cv2.contourArea is above 500 px
# TODO: print one sentence, e.g. "I can see 12 objects"
# TODO: draw the kept contours on a copy and show it

cv2.destroyAllWindows()

# Question: you swap the photo for a webcam. Which of the three steps has to
# change, and which two do not change at all?
# Answer:
