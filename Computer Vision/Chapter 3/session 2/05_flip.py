# USAGE
# python 05_flip.py --image images/OpenCV_Logo.png

import cv2
import argparse
ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

image = cv2.imread(args['images'])
cv2.imshow('opencv_logo', image)

# ------------------- Flip -------------------
# Horizontally
flipped = cv2.flip(image, 1) # Y 
cv2.imshow("Flipped Horizontally", flipped)

# Vertically
flipped = cv2.flip(image, 0)
cv2.imshow("Flipped Vertically", flipped)

# Both axes
flipped = cv2.flip(image, -1)
cv2.imshow("Flipped Horizontally & Vertically", flipped)
cv2.waitKey(0)