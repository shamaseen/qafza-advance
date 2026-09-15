# USAGE
# python 01_morphological.py --image images/qafza.png --noise images/qafza_noise.png

import argparse
import cv2

ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
ap.add_argument("-n", "--noise", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

qafza = cv2.imread(args['images'])
noise = cv2.imread(args['noise'])

cv2.imshow('qafza', qafza)
cv2.waitKey(0)

for i in range(0, 3):
	eroded = cv2.erode(qafza.copy(), None, iterations=i + 1)
	cv2.imshow("Eroded {} times".format(i + 1), eroded)
	cv2.waitKey(0)
cv2.destroyAllWindows()


cv2.imshow('eroded', eroded)
cv2.waitKey(0)
for i in range(0, 3):
	dilated = cv2.dilate(eroded.copy(), None, iterations=i + 1)
	cv2.imshow("Dilated {} times".format(i + 1), dilated)
	cv2.waitKey(0)
cv2.destroyAllWindows()


cv2.imshow('qafza_noise', noise)
cv2.waitKey(0)
kernelSizes = [(3, 3), (5, 5), (7, 7)]
for kernelSize in kernelSizes:
	kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernelSize)
	opening = cv2.morphologyEx(noise.copy(), cv2.MORPH_OPEN, kernel)
	cv2.imshow("Opening: ({}, {})".format(
		kernelSize[0], kernelSize[1]), opening)
	cv2.waitKey(0)
cv2.destroyAllWindows()


cv2.imshow('qafza_noise', noise)
cv2.waitKey(0)
for kernelSize in kernelSizes:
	kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernelSize)
	closing = cv2.morphologyEx(noise.copy(), cv2.MORPH_CLOSE, kernel)
	cv2.imshow("Closing: ({}, {})".format(
		kernelSize[0], kernelSize[1]), closing)
	cv2.waitKey(0)
cv2.destroyAllWindows()


cv2.imshow('qafza', qafza)
cv2.waitKey(0)
for kernelSize in kernelSizes:
	kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernelSize)
	gradient = cv2.morphologyEx(qafza.copy(), cv2.MORPH_GRADIENT, kernel)
	cv2.imshow("Gradient: ({}, {})".format(
		kernelSize[0], kernelSize[1]), gradient)
	cv2.waitKey(0)
cv2.destroyAllWindows()


car = cv2.imread('images/car.png', 0)
rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
blackhat = cv2.morphologyEx(car, cv2.MORPH_BLACKHAT, rectKernel)
tophat = cv2.morphologyEx(car, cv2.MORPH_TOPHAT, rectKernel)

cv2.imshow("Original", car)
cv2.imshow("Blackhat", blackhat)
cv2.imshow("Tophat", tophat)
cv2.waitKey(0)
cv2.destroyAllWindows()
