# USAGE
# python 02_accessing_slicing_updating_pixels.py --image images/OpenCV_Logo.png

import cv2
import argparse
ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())


# ------------------- Accessing individual pixels -------------------
# The origin (0, 0) is the TOP-LEFT corner. x grows to the right (columns),
# y grows downwards (rows).
# An image is a NumPy array, and arrays are indexed [row, column] -> [y, x].
image = cv2.imread(args['images'])
cv2.imshow('opencv_logo', image)

# x = 300 across, y = 200 down -> y comes first
(B, G, R) = image[200, 300]
print("R={}, G={}, B={}".format(R, G, B))

# Find a black pixel
(B, G, R) = image[300, 150]
print("R={}, G={}, B={}".format(R, G, B))

# What if you want to update pixels?
# [startY:endY, startX:endX] -> the top 100 rows, the first 300 columns
update_pixels = image.copy()
update_pixels[0:100, 0:300] = (255,255,255)
cv2.imshow('update_pixels', update_pixels)
cv2.waitKey(0)

# ------------------- Array slicing and cropping -------------------
# Same rule again: rows first, then columns
cropped = image[0:100, 0:300]
cv2.imshow('cropped', cropped)
cv2.waitKey(0)

# shape is (height, width, channels) -> height first, because it counts rows
(h, w, d) = image.shape
cX, cY = (w//2, h//2)   # cX is a COLUMN (an x), cY is a ROW (a y)

# so the row range uses cY and the column range uses cX, in that order
top_left = image[0:cY, 0:cX]
cv2.imshow('top_left', top_left)
cv2.waitKey(0)

# What about the other corners?
top_right = image[0:cY, cX:]
cv2.imshow('top_right', top_right)
cv2.waitKey(0)

bottom_left = image[cY:, 0:cX]
cv2.imshow('bottom_left', bottom_left)
cv2.waitKey(0)

bottom_right = image[cY:, cX:]
cv2.imshow('bottom_right', bottom_right)
cv2.waitKey(0)

# # # Can you crop the word opencv?
# rows 260 to 360 (down the image), columns 50 to 375 (across it)
Open_cv = image[260:360,50:375]
cv2.imshow('Open_cv', Open_cv)
cv2.waitKey(0)

cv2.destroyAllWindows()