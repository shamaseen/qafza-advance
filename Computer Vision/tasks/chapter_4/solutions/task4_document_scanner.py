# USAGE
# python3 solutions/task4_document_scanner.py
#
# Chapter 4, task 4 - Scan a document (worked answer)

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


def order_points(pts):
    """Top-left, top-right, bottom-right, bottom-left."""
    pts = pts.astype("float32")
    total = pts.sum(axis=1)                 # x + y
    diff = np.diff(pts, axis=1).ravel()     # y - x
    return np.array([pts[np.argmin(total)], pts[np.argmin(diff)],
                     pts[np.argmax(total)], pts[np.argmax(diff)]], dtype="float32")


ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=None, help="a photo of a page on a darker background")
args = vars(ap.parse_args())

path = args["image"] or document_path()
doc = cv2.imread(path)
if doc is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)

# ------------------- 1. Edges on a smaller copy -------------------
ratio = doc.shape[0] / 500.0
small = imutils.resize(doc, height=500)
gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
thresh = cv2.threshold(gray, 190, 255, cv2.THRESH_BINARY)[1]
edged = cv2.Canny(thresh, 100, 150)
cv2.imshow("1. edges", edged)
cv2.waitKey(0)

# ------------------- 2. The page outline -------------------
contours = imutils.grab_contours(cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE))
page = None
for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
    approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
    if len(approx) == 4:
        page = approx
        break
if page is None:
    raise SystemExit("no four-cornered outline found -- put the page on a darker background")
outlined = small.copy()
cv2.drawContours(outlined, [page], -1, (0, 255, 0), 2)
cv2.imshow("2. the page", outlined)
cv2.waitKey(0)

# ------------------- 3 and 4. Order the corners and flatten -------------------
corners = order_points(page.reshape(4, 2) * ratio)
(tl, tr, br, bl) = corners
width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
warped = cv2.warpPerspective(doc, cv2.getPerspectiveTransform(corners, target), (width, height))
print("page corners (tl, tr, br, bl):", corners.astype(int).tolist())
print("flattened page: {} x {} px".format(width, height))

# ------------------- 5. Make it look scanned -------------------
scanned = cv2.adaptiveThreshold(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)
cv2.imshow("3. flattened", imutils.resize(warped, height=500))
cv2.imshow("4. scanned", imutils.resize(scanned, height=500))
cv2.waitKey(0)
os.makedirs("output", exist_ok=True)
cv2.imwrite("output/scanned.png", scanned)
cv2.destroyAllWindows()

assert tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1], "corners should come back in order"

# Answer: getPerspectiveTransform maps the first point to the first target, the
# second to the second, and so on. approxPolyDP hands the corners back in
# whatever order it walked the outline, so without sorting, top-left can be sent
# to bottom-right and the page comes out mirrored or folded over itself.
