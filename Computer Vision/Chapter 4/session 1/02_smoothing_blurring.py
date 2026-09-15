# USAGE
# python 02_smoothing_blurring.py --image images/nature.jpg

import argparse
import cv2

ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

image = cv2.imread(args['images'])
cv2.imshow("nature", image)
kernelSizes = [(3, 3), (9, 9), (15, 15)]

for (kX, kY) in kernelSizes:
	blurred = cv2.blur(image, (kX, kY))
	cv2.imshow("Average ({}, {})".format(kX, kY), blurred)
	cv2.waitKey(0)
cv2.destroyAllWindows()


cv2.imshow("Original", image)
for (kX, kY) in kernelSizes:
	blurred = cv2.GaussianBlur(image, (kX, kY), 0)
	cv2.imshow("Gaussian ({}, {})".format(kX, kY), blurred)
	cv2.waitKey(0)
cv2.destroyAllWindows()


cv2.imshow("Original", image)
for k in (3, 9, 15):
	blurred = cv2.medianBlur(image, k)
	cv2.imshow("Median {}".format(k), blurred)
	cv2.waitKey(0)
cv2.destroyAllWindows()
 
    
cv2.imshow("Original", image)
params = [(11, 21, 7), (11, 41, 21), (11, 61, 39)]
for (diameter, sigmaColor, sigmaSpace) in params:
	blurred = cv2.bilateralFilter(image, diameter, sigmaColor, sigmaSpace)
	title = "Blurred d={}, sc={}, ss={}".format(
		diameter, sigmaColor, sigmaSpace)
	cv2.imshow(title, blurred)
	cv2.waitKey(0)