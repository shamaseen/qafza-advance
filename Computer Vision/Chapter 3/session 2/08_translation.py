# USAGE
# python 08_translation.py --image images/OpenCV_Logo.png

import cv2
import numpy as np
import imutils
import argparse
ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

image = cv2.imread(args['images'])
(h, w, d) = image.shape
cv2.imshow('opencv_logo', image)

# ------------------- Translation -------------------
M = np.float32([[1,0,100],[0,1,10]])
tran = cv2.warpAffine(image,M,(w,h))
cv2.imshow('translation using cv2', tran)

tran = imutils.translate(image, 0, 100)
cv2.imshow('translation using imutils', tran)
cv2.waitKey(0)