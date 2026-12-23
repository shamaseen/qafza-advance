# USAGE
# python3 einstein_face.py
# python3 einstein_face.py --image images/EinsteinFace.jpeg
#
# Bonus - Haar face detection on one photo (a demo: run it, then do live_detection.py on your webcam).
# Press any key in the picture window to go on.

import argparse
import os

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=os.path.join(HERE, "images", "EinsteinFace.jpeg"),
                help="path to input image")
args = vars(ap.parse_args())

einstein = cv2.imread(args["image"])
if einstein is None:
    raise SystemExit("could not read " + args["image"])
cv2.imshow("einstein", einstein)
cv2.waitKey(0)

# the face model ships with OpenCV (a Haar cascade: classic detection from before CNNs)
faceCascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml"))
# https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html

gray = cv2.cvtColor(einstein, cv2.COLOR_BGR2GRAY)
# scaleFactor: how much the search window grows each pass; minNeighbors: how many overlapping hits a face needs
# (it merges duplicates, the job NMS does in chapter 6); minSize: ignore anything smaller
faces = faceCascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
print("faces found:", len(faces), [tuple(int(v) for v in f) for f in faces])

for (x, y, w, h) in faces:
    cv2.rectangle(einstein, (x, y), (x + w, y + h), (0, 255, 0), 2)

cv2.imshow("einstein", einstein)
cv2.waitKey(0)
cv2.destroyAllWindows()
