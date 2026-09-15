import argparse
import cv2
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())
image_org= cv2.imread(args['images'])
image=image_org.copy()
image=cv2.GaussianBlur(image, (5, 5), 0)
image=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
kernel = np.ones((7,7),np.uint8)
image = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
(T, image) = cv2.threshold(image,220, 255,
	cv2.THRESH_BINARY)
image = cv2.Canny(image.copy(), 200, 250)

contours, hierarchy = cv2.findContours(image=image, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_SIMPLE )

print(len(contours))
cv2.drawContours(image_org,contours=contours, contourIdx=-1, color=(0, 255, 0), thickness=1, lineType=cv2.LINE_AA)

cv2.imshow("nature", image_org)
cv2.waitKey(0)