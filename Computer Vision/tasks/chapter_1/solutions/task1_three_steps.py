# USAGE
# python3 solutions/task1_three_steps.py
# python3 solutions/task1_three_steps.py --camera
#
# Chapter 1, task 1 - Acquire, process, understand (worked answer)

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
image = None
if args["camera"]:
    cam = cv2.VideoCapture(0)
    ok, frame = cam.read()
    cam.release()
    if ok:
        image, source = frame, "the webcam"
    else:
        print("no webcam frame -- using the photo instead")
if image is None:
    source = args["image"] or image_path("Chapter 4/coins.jpg", "smarties.png")
    image = cv2.imread(source)
    if image is None:
        raise SystemExit("could not read {}".format(source))

(h, w, c) = image.shape
print("acquired from {}: {} rows x {} columns x {} channels".format(source, h, w, c))
cv2.imshow("1. acquired", image)
cv2.waitKey(0)

# ------------------- 2. Process -------------------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (11, 11), 0)
edges = cv2.Canny(blurred, 30, 150)
edges = cv2.dilate(edges, None, iterations=2)
cv2.imshow("2. processed", edges)
cv2.waitKey(0)

# ------------------- 3. Understand -------------------
contours = imutils.grab_contours(cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE))
objects = [cnt for cnt in contours if cv2.contourArea(cnt) > 500]
print("I can see {} objects".format(len(objects)))

output = image.copy()
cv2.drawContours(output, objects, -1, (0, 255, 0), 2)
cv2.putText(output, "{} objects".format(len(objects)), (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
cv2.imshow("3. understood", output)
cv2.waitKey(0)
cv2.destroyAllWindows()

assert len(objects) > 0, "the pipeline found nothing -- check the thresholds"

# Answer: only step 1 changes -- where the numbers come from. Processing and
# understanding work on an array of numbers and never know whether it came from
# a file or a camera.
