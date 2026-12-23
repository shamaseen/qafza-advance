# USAGE
# python 03_splitting_merging_channels.py --image images/OpenCV_Logo.png

import cv2
import numpy as np
import argparse


ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

image = cv2.imread(args['images'])
(h, w, d) = image.shape
cv2.imshow('image', image)


# ------------------- Splitting and Merging Channels -------------------
cv2.imshow('image', image)
cv2.waitKey(0)

(B, G, R) = cv2.split(image)

# show each channel individually
cv2.imshow("Red", R)
cv2.imshow("Green", G)
cv2.imshow("Blue", B)
cv2.waitKey(0)

# merge the image back together again
merged = cv2.merge([B, G, R])
cv2.imshow("Merged", merged)
cv2.waitKey(0)
cv2.destroyAllWindows()

# visualize each channel in color
zeros = np.zeros(image.shape[:2], dtype="uint8")   # zeros, not ones: the other two channels must be off
cv2.imshow("Red", cv2.merge([zeros, zeros, R]))
cv2.imshow("Green", cv2.merge([zeros, G, zeros]))
cv2.imshow("Blue", cv2.merge([B, zeros, zeros]))
cv2.waitKey(0)

