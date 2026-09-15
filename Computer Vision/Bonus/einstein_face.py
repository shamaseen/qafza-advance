# USAGE
# python einstein_face.py --image images/EinsteinFace.jpeg

import argparse
import cv2
import os
    
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True,
	help="path to input image")
args = vars(ap.parse_args())

einstein = cv2.imread(args['image'])
cv2.imshow('einstein', einstein)
cv2.waitKey(0)

cascPath = os.path.dirname(cv2.__file__) + "/data/haarcascade_frontalface_alt2.xml"
faceCascade = cv2.CascadeClassifier(cascPath) # https://www.youtube.com/watch?v=uDkCr5Z7euQ
# https://docs.opencv.org/3.4/d2/d99/tutorial_js_face_detection.html

gray = cv2.cvtColor(einstein, cv2.COLOR_BGR2GRAY)
faces = faceCascade.detectMultiScale(gray, # https://stackoverflow.com/questions/20801015/recommended-values-for-opencv-detectmultiscale-parameters#:~:text=Amongst%20these%20parameters%2C%20you%20need%20to%20pay%20more%20attention%20to%20four%20of%20them%3A
                                     scaleFactor=1.1,
                                     minNeighbors=5,
                                     minSize=(60, 60))

for (x,y,w,h) in faces:
        cv2.rectangle(einstein, (x, y), (x + w, y + h),(0,255,0), 2)
        
cv2.imshow('einstein', einstein)
cv2.waitKey(0)