# USAGE
# python3 coins.py --image images/coins.jpg

import argparse
import cv2
import imutils

    
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True,
	help="path to input image")
args = vars(ap.parse_args())


# ------------------- Read and Display the image -------------------
image = cv2.imread(args['image'])
cv2.imshow('image', image)
cv2.waitKey(0)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv2.imshow('gray', gray)
cv2.waitKey(0)

gauss = cv2.GaussianBlur(gray, (15,15), 0)
cv2.imshow('gauss', gauss)
cv2.waitKey(0)

canny = cv2.Canny(gauss, 90, 170, 3)
cv2.imshow('canny', canny)
cv2.waitKey(0)

dil = cv2.dilate(canny, (3,3), iterations=5)
cv2.imshow('dil', dil)
cv2.waitKey(0)

contours = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
contours = imutils.grab_contours(contours)
output = image.copy()

for cnt in contours:
    cv2.drawContours(output, cnt, -1, (0, 255, 0), 3)
    cv2.imshow('output', output)
    cv2.waitKey(0)
    
text = "I found {} objects!".format(len(contours))
cv2.putText(output, text, (10, 20),  cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
cv2.imshow('output', output)
cv2.waitKey(0)

# Can you get the center of each coin?
for c in contours:
    M = cv2.moments(c)
    cX = int(M["m10"] / M["m00"])
    cY = int(M["m01"] / M["m00"])
    cv2.circle(output, (cX, cY), 4, (255, 255, 255), -1)
    cv2.putText(output, "center", (cX - 20, cY - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
cv2.imshow('centers', output)
cv2.waitKey(0)