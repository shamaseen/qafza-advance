# USAGE
# python3 solutions/task1_image_basics.py --image "../../Chapter 3/session 2/images/jp.png"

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
ap.add_argument("-i", "--image", default=None,
	help="path to input image")
args = vars(ap.parse_args())
args["image"] = args["image"] or image_path("Chapter 3/session 2/images/jp.png", "fruits.jpg")

image = cv2.imread(args["image"])
if image is None:
	raise SystemExit("could not read {}".format(args["image"]))

# ------------------- 1. Dimensions and pixels -------------------
(h, w, c) = image.shape
print("height={}, width={}, channels={}".format(h, w, c))
(b, g, r) = image[0, 0]
print("pixel (0,0) -> B={}, G={}, R={}".format(b, g, r))

corner = image.copy()
corner[0:50, 0:50] = (0, 0, 255)      # BGR -> red
cv2.imshow("red corner", corner)
cv2.waitKey(0)

# ------------------- 2. Crop the ROI -------------------
roi = image[50:250, 100:350]
cv2.imshow("roi", roi)
cv2.waitKey(0)

# ------------------- 3. Draw on a copy -------------------
output = image.copy()
cv2.rectangle(output, (100, 50), (350, 250), (0, 255, 0), 2)
cv2.putText(output, "ROI", (100, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
cv2.imshow("annotated", output)
cv2.waitKey(0)

# ------------------- 4. Resize keeping the ratio -------------------
new_w = 400
ratio = new_w / w
resized = cv2.resize(image, (new_w, int(h * ratio)))
cv2.imshow("resized by hand", resized)
cv2.waitKey(0)

cv2.imshow("resized with imutils", imutils.resize(image, width=400))
cv2.waitKey(0)

# ------------------- 5. Flip, rotate, translate -------------------
cv2.imshow("flipped", cv2.flip(image, 1))
cv2.waitKey(0)

cv2.imshow("rotated 45", imutils.rotate(image, 45))
cv2.waitKey(0)

# same rotation without imutils, so the matrix is visible
M = cv2.getRotationMatrix2D((w // 2, h // 2), 45, 1.0)
cv2.imshow("rotated 45 (raw)", cv2.warpAffine(image, M, (w, h)))
cv2.waitKey(0)

M = cv2.getRotationMatrix2D((w // 2, h // 2), 0, 1.0)
M[0, 2] += 50   # shift right
M[1, 2] += 30   # shift down
cv2.imshow("translated", cv2.warpAffine(image, M, (w, h)))
cv2.waitKey(0)

# ------------------- 6. Save -------------------
os.makedirs("output", exist_ok=True)
cv2.imwrite("output/task1_annotated.png", output)
print("saved output/task1_annotated.png")
cv2.destroyAllWindows()

# Answer: cv2.resize(image, (200, 200)) forces both sides to 200 px, so the
# width/height ratio changes and the picture is squeezed. imutils.resize sets
# one side and computes the other from the original ratio, so nothing is
# distorted.
