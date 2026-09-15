# USAGE
# python3 solutions/task4_quadrants.py
#
# Chapter 3, task 4 - Four quarters, sliced the right way round (worked answer)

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
ap.add_argument("-i", "--image", default=None, help="path to an image that is not square")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 3/session 3/images/OpenCV_Logo.png", "opencv-logo.png")
image = cv2.imread(path)
if image is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)


def restack(q):
    return np.vstack([np.hstack([q["top_left"], q["top_right"]]),
                      np.hstack([q["bottom_left"], q["bottom_right"]])])


# ------------------- 1. The centre -------------------
(h, w) = image.shape[:2]
cX, cY = w // 2, h // 2
print("image is {} wide and {} tall, so cX={} (a column) and cY={} (a row)".format(w, h, cX, cY))

# ------------------- 2. Four quarters -------------------
right = {"top_left": image[0:cY, 0:cX], "top_right": image[0:cY, cX:],
         "bottom_left": image[cY:, 0:cX], "bottom_right": image[cY:, cX:]}
for name, q in right.items():
    print("  {:<13} {} rows x {} columns".format(name, q.shape[0], q.shape[1]))
    cv2.imshow(name, q)
cv2.waitKey(0)

# ------------------- 3. Prove it -------------------
print("stacked back == original:", np.array_equal(restack(right), image))

# ------------------- 4. The mistake -------------------
wrong = {"top_left": image[0:cX, 0:cY], "top_right": image[0:cX, cY:],
         "bottom_left": image[cX:, 0:cY], "bottom_right": image[cX:, cY:]}
print("\nthe same slices with x and y swapped:")
for name, q in wrong.items():
    print("  {:<13} {} rows x {} columns".format(name, q.shape[0], q.shape[1]))
print("{} different sizes, where real quarters have 1".format(len({q.shape[:2] for q in wrong.values()})))
print("and yet stacked back == original:", np.array_equal(restack(wrong), image))
cv2.destroyAllWindows()

assert np.array_equal(restack(right), image)
heights = [q.shape[0] for q in right.values()]
widths = [q.shape[1] for q in right.values()]
assert max(heights) - min(heights) <= 1 and max(widths) - min(widths) <= 1

# Answer: any cut through a picture stacks back into the picture -- the pixels
# were never lost, only divided in the wrong place. Swapping x and y cuts the
# rows at half the WIDTH and the columns at half the HEIGHT, so the pieces are
# not quarters: on a picture wider than it is tall, they come out four different
# sizes. On a square picture the mistake is invisible, which is how it survives.
