# USAGE
# python3 task4_document_scanner.py
#
# Chapter 4, task 4 - Scan a document
# Edges, contours, and one new trick: find the page's four corners and warp
# them flat, the way a phone scanner app does.
# The worked answer is in solutions/task4_document_scanner.py.

import argparse
import os
import time
import urllib.request

import cv2
import numpy as np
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


def make_page(path):
    """If the course photo is missing: a printed page, photographed at an angle."""
    flat = np.full((700, 500, 3), 245, dtype="uint8")
    cv2.putText(flat, "QAFZA", (40, 110), cv2.FONT_HERSHEY_DUPLEX, 3.0, (30, 30, 30), 6, cv2.LINE_AA)
    for i, y in enumerate(range(200, 660, 38)):
        cv2.line(flat, (40, y), (460 - (i % 3) * 60, y), (60, 60, 60), 6)
    src = np.float32([[0, 0], [500, 0], [500, 700], [0, 700]])
    dst = np.float32([[150, 90], [560, 60], [600, 760], [110, 800]])
    photo = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (720, 900), borderValue=(60, 50, 45))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, photo)
    return path


def document_path():
    found = find_course_file("Chapter 4/practice/images/milstein-backing.jpeg")
    if found:
        return found
    cache = os.path.join(HERE, "images", "page.png")
    return cache if os.path.exists(cache) else make_page(cache)


ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=None, help="a photo of a page on a darker background")
args = vars(ap.parse_args())

path = args["image"] or document_path()
doc = cv2.imread(path)
if doc is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)

# ------------------- 1. Edges on a smaller copy -------------------
# TODO: keep the original; make a copy 500 px tall with imutils.resize and
#       remember ratio = original height / 500
# TODO: grayscale, cv2.threshold at 190, then cv2.Canny(thresh, 100, 150)

# ------------------- 2. The page outline -------------------
# TODO: external contours, sorted by cv2.contourArea, the five largest
# TODO: for each: cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
#       -- the first one with exactly 4 points is the page. Draw it.

# ------------------- 3. Put the corners in order -------------------
# TODO: write order_points(pts) returning top-left, top-right, bottom-right, bottom-left
#       hint: x + y is smallest at top-left and largest at bottom-right;
#             y - x is smallest at top-right and largest at bottom-left

# ------------------- 4. Flatten it -------------------
# TODO: scale the corners back up by ratio and order them
# TODO: width = the longer of the top and bottom edges; height = the longer side edge
# TODO: cv2.getPerspectiveTransform(corners, target) and cv2.warpPerspective on the ORIGINAL

# ------------------- 5. Make it look scanned -------------------
# TODO: cv2.adaptiveThreshold on the flattened page, show it, save output/scanned.png

cv2.destroyAllWindows()

# Question: why do the corners have to be sorted before getPerspectiveTransform?
# Answer:
