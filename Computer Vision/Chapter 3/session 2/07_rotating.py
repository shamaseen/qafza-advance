# USAGE
# python 07_rotating.py --image images/OpenCV_Logo.png

import cv2
import imutils
import argparse
ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

image = cv2.imread(args['images'])
(h, w, d) = image.shape
cv2.imshow('opencv_logo', image)

# ------------------- Rotating -------------------
center = (w // 2, h // 2)
M = cv2.getRotationMatrix2D(center, 45, 1.0)
rotated = cv2.warpAffine(image, M, (w, h))
cv2.imshow('rotate using cv2', rotated)

rotated = imutils.rotate(image, 45)
cv2.imshow('rotate2 using imutils', rotated)
cv2.waitKey(0)

rotated = imutils.rotate_bound(image, 45)
cv2.imshow('rotate_bound', rotated)
cv2.waitKey(0)