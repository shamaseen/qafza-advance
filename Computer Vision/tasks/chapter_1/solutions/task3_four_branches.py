# USAGE
# python3 solutions/task3_four_branches.py
#
# Chapter 1, task 3 - The four branches, on one photo (worked answer)

import argparse
import os
import time
import urllib.request

import cv2
import imutils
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
ap.add_argument("-i", "--image", default=None, help="path to a photo of separate objects")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 4/coins.jpg", "smarties.png")
image = cv2.imread(path)
if image is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)


def find_objects(img):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (11, 11), 0)
    edges = cv2.dilate(cv2.Canny(gray, 30, 150), None, iterations=2)
    contours = imutils.grab_contours(cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE))
    return [cnt for cnt in contours if cv2.contourArea(cnt) > 500]


def centres(contours):
    out = []
    for cnt in contours:
        m = cv2.moments(cnt)
        out.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    return np.array(out)


objects = find_objects(image)

# ------------------- 1. Classification -------------------
print("classification:", "coins" if objects else "no coins")

# ------------------- 2. Detection -------------------
boxes = [cv2.boundingRect(cnt) for cnt in objects]
detected = image.copy()
for (x, y, w, h) in boxes:
    cv2.rectangle(detected, (x, y), (x + w, y + h), (0, 255, 0), 2)
print("detection: {} boxes, the first one (x, y, w, h) = {}".format(len(boxes), boxes[0] if boxes else None))
cv2.imshow("2. detection", detected)
cv2.waitKey(0)

# ------------------- 3. Segmentation -------------------
mask = np.zeros(image.shape[:2], dtype="uint8")
cv2.drawContours(mask, objects, -1, 255, -1)
print("segmentation: {:.0%} of the pixels are coin".format((mask > 0).mean()))
cv2.imshow("3. segmentation", mask)
cv2.waitKey(0)

# ------------------- 4. Tracking -------------------
dx, dy = 25, -15
M = np.float32([[1, 0, dx], [0, 1, dy]])
frame2 = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), borderValue=(255, 255, 255))
a, b = centres(objects), centres(find_objects(frame2))
nearest = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).argmin(axis=1)
moves = b[nearest] - a
median = np.median(moves, axis=0)

tracked = frame2.copy()
for (x1, y1), (x2, y2) in zip(a, b[nearest]):
    cv2.arrowedLine(tracked, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2, tipLength=0.4)
print("tracking: {} objects in frame 1, {} in frame 2, median move ({:.1f}, {:.1f}) px -- the true move was ({}, {})"
      .format(len(a), len(b), median[0], median[1], dx, dy))
cv2.imshow("4. tracking", tracked)
cv2.waitKey(0)
cv2.destroyAllWindows()

assert np.allclose(median, (dx, dy), atol=3), "tracking should recover the camera move"

# Answer: classification still works -- there are coins. The other three all
# go wrong the same way: two touching coins become one contour, so you get one
# box, one blob and one track where there should be two. Pulling touching
# objects apart is what instance segmentation (Chapter 6) is for.
