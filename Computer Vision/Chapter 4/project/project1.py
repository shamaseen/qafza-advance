import argparse
import cv2
ap = argparse.ArgumentParser()

ap.add_argument("-i", "--images", required=True,
 	help="Image Path")
args = vars(ap.parse_args())
image_org= cv2.imread(args['images'])
image=image_org.copy()
image=cv2.GaussianBlur(image, (5, 5), 0)
image=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
(T, image) = cv2.threshold(image,200, 255,
	cv2.THRESH_BINARY)

image = cv2.Canny(image.copy(), 230, 250)
cv2.imshow("nature", image)
cv2.waitKey(0)

contours, hierarchy = cv2.findContours(image=image, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_SIMPLE )
cv2.drawContours(image_org,contours=contours, contourIdx=-1, color=(0, 255, 0), thickness=1, lineType=cv2.LINE_AA)
# add text
x,y,w,h = 0,0,0,35
cv2.putText(img=image_org, text=f"number of contours is {len(contours)} ",org=(x + int(w),y + int(h)), fontFace=cv2.FONT_HERSHEY_DUPLEX, fontScale=1, color=(255,0,0), thickness=1)
cv2.imshow("nature", image_org)
cv2.waitKey(0)