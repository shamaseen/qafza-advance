# USAGE
# python 03_draw.py --image images/portrait.jpg

import cv2
import argparse
ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())

portrait = cv2.imread(args['images'])
(h, w, d) = portrait.shape
cv2.imshow('portrait', portrait)

# Drawing 

# ------------------- Rectangle -------------------
output = portrait.copy()
cv2.rectangle(output, (165, 165), (225, 225), (0, 0, 255), 2)
cv2.imshow('rectangle' ,output)
cv2.waitKey(0)

# Start coordinate, here (165, 165)
# represents the top left corner of rectangle
# Ending coordinate, here (225, 225)
# represents the bottom right corner of rectangle

# Draw a rectangle around his face


# ------------------- Circle -------------------
output = portrait.copy()
cv2.circle(output, (30, 50), 10, (0, 0, 255), 1)
cv2.imshow('circle', output)
cv2.waitKey(0)

# ------------------- Line -------------------
output = portrait.copy()
cv2.line(output, (0, 0), (200, 200), (0, 255, 0), 3)
cv2.imshow('line', output)
cv2.waitKey(0)

# ------------------- Text -------------------
output = portrait.copy()
cv2.putText(output, "Hey Qafza, this is a portrait!", (70, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
cv2.imshow('text', output)
cv2.waitKey(0)
