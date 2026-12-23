from imutils.perspective import four_point_transform
from skimage.filters import threshold_local
import argparse
import cv2
import imutils
import matplotlib.pyplot as plt
import numpy as np

image=cv2.imread('images/Invoice1.jpeg')
cv2.imshow('image', image)
cv2.waitKey(0)
ratio = image.shape[0] / 500
doc = image.copy()
doc = imutils.resize(doc, height=500)
doc = cv2.cvtColor(doc, cv2.COLOR_BGR2GRAY)
doc=cv2.GaussianBlur(doc,(1,1),0)
doc = cv2.threshold(doc, 150, 255, cv2.THRESH_BINARY)[1]
doc = cv2.Canny(doc, 150, 200)
contours = cv2.findContours(doc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
contours = imutils.grab_contours(contours)
contours = sorted(contours, key=cv2.contourArea, reverse = True)[:20]
cv2.imshow('image', doc)
cv2.waitKey(0)

screenCnt = None   # stays None when no outline has 4 corners
for c in contours:
	peri = cv2.arcLength(c, True)# المحيط وTrue يعني مسكر
	approx = cv2.approxPolyDP(c, 0.02* peri, True) #
	if len(approx) == 4:
		screenCnt = approx
		break
if screenCnt is None:   # say so, instead of a NameError on the next line
	raise SystemExit("No outline with 4 corners was found: try a photo with the whole page on a darker "
	                 "background, or change the threshold above.")
cv2.drawContours(doc, [screenCnt], -1, (0, 255, 0), 2)
cv2.imshow('doc', doc)
cv2.waitKey(0)

output = four_point_transform(image, screenCnt.reshape(4, 2)*ratio)
output = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
T = threshold_local(output, 11, offset = 10) # https://scikit-image.org/docs/stable/api/skimage.filters.html#threshold-local:~:text=Li%20thresholding-,threshold_local%C2%B6,-skimage.filters.
output = (output > T).astype("uint8") * 255 # https://stackoverflow.com/questions/49459459/threshold-local-returns-a-different-result-than-threshold-adaptive-in-scikit-ima
# print(T)
# print(output)
cv2.imshow('output', output)
cv2.waitKey(0)
cv2.destroyAllWindows()