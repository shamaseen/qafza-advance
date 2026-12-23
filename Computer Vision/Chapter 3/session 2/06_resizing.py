# USAGE
# python 06_resizing.py --image images/jp.png

import cv2
import argparse
import imutils

ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True, help="Image Path")
args = vars(ap.parse_args())

image = cv2.imread(args['images'])
(h, w, d) = image.shape
cv2.imshow('image', image)
cv2.waitKey(0)

# ------------------- Resizing -------------------
resized = cv2.resize(image, (200, 200))
cv2.imshow('resized 1', resized)
cv2.waitKey(0)

new_w = 200
r_w = new_w / w
new_h = int(h * r_w)
dim = (new_w, new_h)
resized = cv2.resize(image, dim)
cv2.imshow('resized 2', resized)
cv2.waitKey(0)

resized = imutils.resize(image, width=200)
cv2.imshow('resized 3', resized)
cv2.waitKey(0)
cv2.destroyAllWindows()

# interpolation
path = 'images/portrait.jpg'
portrait = cv2.imread(path)

methods = [
	("cv2.INTER_NEAREST", cv2.INTER_NEAREST),
	("cv2.INTER_LINEAR", cv2.INTER_LINEAR),
	("cv2.INTER_AREA", cv2.INTER_AREA),
	("cv2.INTER_CUBIC", cv2.INTER_CUBIC),
	("cv2.INTER_LANCZOS4", cv2.INTER_LANCZOS4)]

cv2.imshow('portrait', portrait)
for i, (name, method) in enumerate(methods):
    resized = imutils.resize(portrait, width=portrait.shape[1] * 2, inter=method)
    cv2.imshow("Method: {}".format(name), resized)
    cv2.waitKey(0)
cv2.destroyAllWindows()

# If you are enlarging the image, you should prefer to use INTER_LINEAR or INTER_CUBIC interpolation.
# If you are shrinking the image, you should prefer to use INTER_AREA interpolation.