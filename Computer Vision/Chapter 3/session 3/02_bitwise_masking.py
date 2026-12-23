# USAGE
# python 02_bitwise_masking.py --image images/portrait.jpg

import cv2
import numpy as np
import argparse


ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

portrait = cv2.imread(args['images'])
(h, w, d) = portrait.shape
cv2.imshow('portrait', portrait)


# ------------------- Bitwise -------------------
rectangle = np.zeros((300, 300), dtype="uint8")
cv2.rectangle(rectangle, (25, 25), (275, 275), 255, -1)
cv2.imshow("Rectangle", rectangle)

circle = np.zeros((300, 300), dtype = "uint8")
cv2.circle(circle, (150, 150), 150, 255, -1)
cv2.imshow("Circle", circle)
cv2.waitKey(0)

bitwiseAnd = cv2.bitwise_and(rectangle, circle)
cv2.imshow("AND", bitwiseAnd)
cv2.waitKey(0)

bitwiseOr = cv2.bitwise_or(rectangle, circle)
cv2.imshow("OR", bitwiseOr)
cv2.waitKey(0)

bitwiseXor = cv2.bitwise_xor(rectangle, circle)
cv2.imshow("XOR", bitwiseXor)
cv2.waitKey(0)

bitwiseNot = cv2.bitwise_not(circle)
cv2.imshow("NOT", bitwiseNot)
cv2.waitKey(0)
cv2.destroyAllWindows()


# ------------------- Masking -------------------
cv2.imshow('portrait', portrait)

mask = np.zeros(portrait.shape[:2], dtype="uint8")
cv2.rectangle(mask, (130, 25), (190, 90), 255, -1)
cv2.imshow("Rectangular Mask", mask)
cv2.waitKey(0)

masked = cv2.bitwise_and(portrait, portrait, mask=mask)
cv2.imshow("Mask Applied to Image", masked)
cv2.waitKey(0)