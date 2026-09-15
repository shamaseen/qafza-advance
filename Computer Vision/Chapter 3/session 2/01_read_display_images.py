# USAGE
# python 01_read_display_images.py --image images/OpenCV_Logo.png

import cv2
import argparse
ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

# ------------------- Read and Display the image -------------------
image = cv2.imread(args['images'])
(h, w, d) = image.shape 
print("width={}, height={}, depth={}".format(w, h, d))
cv2.imshow('opencv_logo', image)
cv2.waitKey(0)


# How to save an image using OpenCV?
cv2.imwrite('images/save.png', image)
