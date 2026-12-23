# USAGE
# python 01_image_arithmetic.py --image images/nature.jpeg

import cv2
import numpy as np
import argparse


ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

nature = cv2.imread(args['images'])
(h, w, d) = nature.shape
cv2.imshow('nature', nature)


# ------------------- Image Arithmetic -------------------
print(cv2.add(np.uint8([[200]]), np.uint8([[100]]))) 
print(cv2.subtract(np.uint8([[50]]), np.uint8([[100]]))) 

# # numpy will loop again instead of clipping
print(np.add(np.uint8(200), np.uint8(100)))
print(np.subtract(np.uint8([50]), np.uint8([100]))) 

M = np.ones(nature.shape, dtype='uint8') * 100
added = cv2.add(nature, M)
cv2.imshow('Lighter', added)

M = np.ones(nature.shape, dtype='uint8') * 100
subtract = cv2.subtract(nature, M)
cv2.imshow('Darker', subtract)
cv2.waitKey(0)
cv2.destroyAllWindows()