# USAGE
# python3 solutions/task2_pixels_bgr.py
#
# Chapter 2, task 2 - One pixel, three numbers (worked answer)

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
(h, w) = image.shape[:2]
x, y = min(300, w - 1), min(200, h - 1)
(B, G, R) = image[y, x]
print("pixel at (x={}, y={}): B={}, G={}, R={}".format(x, y, B, G, R))

# ------------------- 2. Three pure colours -------------------
patches = []
for bgr, name in [((255, 0, 0), "blue"), ((0, 255, 0), "green"), ((0, 0, 255), "red")]:
    patch = np.full((100, 100, 3), bgr, dtype="uint8")
    cv2.putText(patch, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    patches.append(patch)
strip = np.hstack(patches)
cv2.imshow("(255, 0, 0)   (0, 255, 0)   (0, 0, 255)", strip)
cv2.waitKey(0)

# ------------------- 3. The trap -------------------
swapped = image[:, :, ::-1]
cv2.imshow("left: what OpenCV means    right: the same numbers read as RGB", np.hstack([image, swapped]))
cv2.waitKey(0)

# ------------------- 4. Mix a colour -------------------
painted = image.copy()
painted[10:50, 10:50] = (0, 255, 255)
cv2.imshow("a yellow square", painted)
cv2.waitKey(0)
# Yellow light is red plus green, so it is (0, 255, 255): no blue, full green, full red.

# ------------------- 5. Find the reddest pixel -------------------
row, col = np.unravel_index(np.argmax(image[:, :, 2]), image.shape[:2])
print("the reddest pixel is at (x={}, y={}) with R={}".format(col, row, image[row, col, 2]))
cv2.destroyAllWindows()

assert strip[90, 90].tolist() == [255, 0, 0]
assert strip[90, 190].tolist() == [0, 255, 0]
assert strip[90, 290].tolist() == [0, 0, 255]
