# USAGE
# python3 solutions/task2_edges_coins.py --image "../../Chapter 4/coins.jpg"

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
ap.add_argument("-i", "--image", default=None,
	help="path to input image")
ap.add_argument("-a", "--min-area", type=float, default=500.0,
	help="drop contours smaller than this")
args = vars(ap.parse_args())
args["image"] = args["image"] or image_path("Chapter 4/coins.jpg", "smarties.png")


def auto_canny(gray, sigma=0.33):
	# thresholds derived from the median intensity - no magic numbers per image
	v = np.median(gray)
	lower = int(max(0, (1.0 - sigma) * v))
	upper = int(min(255, (1.0 + sigma) * v))
	return cv2.Canny(gray, lower, upper)


image = cv2.imread(args["image"])
if image is None:
	raise SystemExit("could not read {}".format(args["image"]))

# ------------------- 1. Gray + blur -------------------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (7, 7), 0)
cv2.imshow("blurred", blurred)
cv2.waitKey(0)

# ------------------- 2. Sobel magnitude and orientation -------------------
gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
(magnitude, orientation) = cv2.cartToPolar(gx, gy, angleInDegrees=True)
cv2.imshow("gradient magnitude", cv2.convertScaleAbs(magnitude))
cv2.waitKey(0)
print("orientation range: {:.1f} .. {:.1f} degrees".format(orientation.min(), orientation.max()))

# ------------------- 3. Canny, fixed vs automatic -------------------
fixed = cv2.Canny(blurred, 90, 170)
auto = auto_canny(blurred)
cv2.imshow("fixed | auto", np.hstack([fixed, auto]))
cv2.waitKey(0)

# ------------------- 4. Close the outlines and find contours -------------------
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
dilated = cv2.dilate(auto, kernel, iterations=2)
cv2.imshow("dilated", dilated)
cv2.waitKey(0)

contours = cv2.findContours(dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = imutils.grab_contours(contours)
coins = [c for c in contours if cv2.contourArea(c) >= args["min_area"]]
print("contours found: {} -> kept after the area filter: {}".format(len(contours), len(coins)))

# ------------------- 5. Draw every coin -------------------
output = image.copy()
for (i, c) in enumerate(coins):
	cv2.drawContours(output, [c], -1, (0, 255, 0), 2)

	M = cv2.moments(c)
	if M["m00"] == 0:          # degenerate contour, no center to compute
		continue
	cX = int(M["m10"] / M["m00"])
	cY = int(M["m01"] / M["m00"])
	cv2.circle(output, (cX, cY), 4, (255, 255, 255), -1)

	((x, y), radius) = cv2.minEnclosingCircle(c)
	cv2.circle(output, (int(x), int(y)), int(radius), (0, 0, 255), 2)
	print("coin #{}: center=({}, {})  radius={:.1f} px".format(i + 1, cX, cY, radius))

cv2.putText(output, "I found {} coins".format(len(coins)), (10, 30),
	cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
cv2.imshow("coins", output)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Answer: without the dilate the Canny outlines keep small gaps, so a coin is no
# longer a closed ring. findContours then traces an open arc, whose contourArea
# is close to 0, and the >= 500 px filter throws it away - the count comes out
# too LOW. Drop the area filter as well and it swings the other way: every
# fragment counts as its own object.
