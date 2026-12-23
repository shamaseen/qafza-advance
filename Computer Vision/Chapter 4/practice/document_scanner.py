# USAGE
# python3 document_scanner.py --image images/milstein-backing.jpeg

from imutils.perspective import four_point_transform
from skimage.filters import threshold_local
import argparse
import cv2
import imutils

    
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True,
	help="path to input image")
args = vars(ap.parse_args())


# ------------------- Read and Display the image -------------------
doc = cv2.imread(args['image'])
cv2.imshow('doc', doc)
cv2.waitKey(0)

orig = doc.copy()
print(doc.shape)


# ------------------- Edge detection -------------------
ratio = doc.shape[0] / 500
doc = imutils.resize(doc, height=500)
print(doc.shape)

gray = cv2.cvtColor(doc, cv2.COLOR_BGR2GRAY)
thresh = cv2.threshold(gray, 190, 255, cv2.THRESH_BINARY)[1]
edged = cv2.Canny(thresh, 100, 150)
cv2.imshow('edged', edged)
cv2.waitKey(0)


# ------------------- Finding Contours -------------------
contours = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
contours = imutils.grab_contours(contours)
contours = sorted(contours, key=cv2.contourArea, reverse = True)[:5]

# cv2.arcLength() is used to calculate the perimeter of the contour.
# If the second argument is True then it considers the contour to be closed.
# Then this perimeter is used to calculate the epsilon value for cv2.approxPolyDP()
# function with a precision factor for approximating a shape

screenCnt = None   # stays None when no outline has 4 corners
for c in contours:
	peri = cv2.arcLength(c, True)
	approx = cv2.approxPolyDP(c, 0.02 * peri, True)
	if len(approx) == 4:
		screenCnt = approx
		break
if screenCnt is None:   # say so, instead of a NameError on the next line
	raise SystemExit("No outline with 4 corners was found: try a photo with the whole page on a darker "
	                 "background, or change the threshold above.")
cv2.drawContours(doc, [screenCnt], -1, (0, 255, 0), 2)
cv2.imshow('doc', doc)
cv2.waitKey(0)


# ------------------- Apply a Perspective Transform & Threshold -------------------
# print(screenCnt)
# print(screenCnt.shape)

# print(screenCnt.reshape(4, 2))
# print(screenCnt.reshape(4, 2) * ratio)

output = four_point_transform(orig, screenCnt.reshape(4, 2) * ratio)
output = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
T = threshold_local(output, 11, offset = 10) # https://scikit-image.org/docs/stable/api/skimage.filters.html#threshold-local:~:text=Li%20thresholding-,threshold_local%C2%B6,-skimage.filters.
output = (output > T).astype("uint8") * 255 # https://stackoverflow.com/questions/49459459/threshold-local-returns-a-different-result-than-threshold-adaptive-in-scikit-ima
# print(T)
# print(output)
cv2.imshow('output', output)
cv2.waitKey(0)

