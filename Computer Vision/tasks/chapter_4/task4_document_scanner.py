# USAGE
# python3 task4_document_scanner.py                        # the course photo of a page at an angle
# python3 task4_document_scanner.py --image my_page.jpg    # your own photo: a page on a darker background
#
# Chapter 4, task 4 - Scan a document: four corners, put in order, warped flat
# Practises: deck *Edges, contours and the count* (Computer Vision/Chapter 4/slides/sessions_3_4.html), slides
# "Two thresholds decide which pixels are edges", "auto_canny sets both thresholds 33% either side of each image's median",
# "A contour is the list of points around one white region",
# "Four corners flatten a tilted price tag: the final project's first step", "Three calls flatten any page: corners, the perspective matrix, the warp";
# deck *The picture draws its own mask* (sessions_1_2.html), slide "adaptiveThreshold gives every pixel its own T, from its own neighbourhood".
# NEW here: cv2.approxPolyDP (an outline with fewer corners), cv2.getPerspectiveTransform and
# cv2.warpPerspective (a picture of a plane, seen straight on). Chapter 4's practice/document_scanner.py does the
# same with imutils' four_point_transform; here you write that function yourself.
# Course order: CV 1-4 -> deep learning -> CV 5-6 -> NLP -> GenAI -> Final Project. You are in CV chapter 4.
# Final Project, part A1: the price-tag scanner finds the tag, warps it flat and reads it. This is that first half.
# Kept as a script on purpose: it is a tool you run on your own photos. Press any key to close each window.

import sys as _sys  # a TODO left undone prints its name, not a traceback
_sys.excepthook = lambda t, e, tb: (print("\n%s - fill it in and run again" % e) if t is NotImplementedError
                                    else _sys.__excepthook__(t, e, tb))

import argparse
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent / "output"


def course_file(name):
    """Walk up from this script's folder; None when the course file is not there."""
    for folder in Path(__file__).resolve().parents:
        if (folder / name).exists():
            return str(folder / name)
    return None


def make_page():
    """If the course photo is missing: a printed page, photographed at an angle (drawn, no download)."""
    flat = np.full((700, 500, 3), 245, dtype="uint8")
    cv2.putText(flat, "QAFZA", (40, 110), cv2.FONT_HERSHEY_DUPLEX, 3.0, (30, 30, 30), 6, cv2.LINE_AA)
    for i, y in enumerate(range(200, 660, 38)):
        cv2.line(flat, (40, y), (460 - (i % 3) * 60, y), (60, 60, 60), 6)
    src = np.float32([[0, 0], [500, 0], [500, 700], [0, 700]])
    dst = np.float32([[150, 90], [560, 60], [600, 760], [110, 800]])
    return cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (720, 900), borderValue=(60, 50, 45))


def show(title, picture, height=500):
    """One window, scaled to a fixed height so big photos fit the screen."""
    scale = height / picture.shape[0]
    cv2.imshow(title, cv2.resize(picture, (int(picture.shape[1] * scale), height)))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=None, help="a photo of a page on a darker background")
args = vars(ap.parse_args())
path = args["image"] or course_file("Computer Vision/Chapter 4/practice/images/milstein-backing.jpeg")
doc = cv2.imread(path) if path else make_page()
if doc is None:
    raise SystemExit("could not read %s" % path)
print("using", path or "a drawn page (the course photo was not found)")

# ------------------- 1. Edges on a smaller copy -------------------
# >>> TODO 1: `ratio` = original height / 500; `small`, a copy 500 px tall; `gray`; `page_mask`, a threshold at 190;
#             `edged`, Canny 100 / 150 of the mask
# hint: small = cv2.resize(doc, (int(doc.shape[1] / ratio), 500)); a white page on a dark table passes 190
raise NotImplementedError("TODO 1 is not done yet")
assert edged.shape == (500, small.shape[1]) and edged.max() == 255, "a 500-px-tall edge picture"
show("1. edges", edged)

# ------------------- 2. The page outline -------------------
# >>> TODO 2: `page`: among the five largest external contours, the first whose approxPolyDP outline has 4 corners
# hint: outlines, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# hint: approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True) keeps corners within 2% of the perimeter
raise NotImplementedError("TODO 2 is not done yet")
if page is None:
    raise SystemExit("no four-cornered outline found: put the page on a darker background")
outlined = small.copy()
cv2.drawContours(outlined, [page], -1, (0, 255, 0), 2)
show("2. the page", outlined)


# ------------------- 3. Put the corners in order -------------------
# >>> TODO 3: order_points(pts) returns top-left, top-right, bottom-right, bottom-left
# hint: x + y is smallest at the top-left and largest at the bottom-right
# hint: y - x is smallest at the top-right and largest at the bottom-left (np.diff(pts, axis=1))
raise NotImplementedError("TODO 3 is not done yet")


corners = order_points(page.reshape(4, 2) * ratio)                  # back to the original's pixels
(tl, tr, br, bl) = corners
assert tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1], "corners come back in order"
assert np.array_equal(order_points(corners[[2, 0, 3, 1]]), corners), "the order does not depend on the input order"

# ------------------- 4. Flatten it -------------------
# >>> TODO 4: `width` (longer of top and bottom edge), `height` (longer side), `target` (the four corners of that
#             rectangle), `M` (the perspective matrix) and `warped` (the ORIGINAL photo, flattened)
# hint: np.linalg.norm(br - bl) is the bottom edge's length
# hint: cv2.getPerspectiveTransform(corners, target), then cv2.warpPerspective(doc, M, (width, height))
raise NotImplementedError("TODO 4 is not done yet")
print("page corners (tl, tr, br, bl):", corners.astype(int).tolist(), "| flattened: %d x %d px" % (width, height))
assert warped.shape[:2] == (height, width)
assert np.allclose(cv2.perspectiveTransform(corners[None], M)[0], target, atol=1e-3), "each corner lands on its target"

# ------------------- 5. Make it look scanned -------------------
# >>> TODO 5: `scanned`, an adaptive threshold of the flattened page (Gaussian, blockSize 21, C 10), saved as output/scanned.png
# hint: cv2.adaptiveThreshold(gray_page, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)
raise NotImplementedError("TODO 5 is not done yet")
assert (scanned > 0).mean() > 0.5, "a scanned page is mostly white paper"
show("3. flattened", warped)
show("4. scanned", scanned)
print("saved", OUT / "scanned.png")

# ------------------- 6. Explain -------------------
# >>> TODO 6: in `answer`, two sentences: why must the corners be sorted before getPerspectiveTransform?
raise NotImplementedError("TODO 6 is not done yet")
print(answer)
