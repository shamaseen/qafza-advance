# USAGE
# python3 solutions/live_detection.py        (press q in the video window to quit)
#
# Bonus - live face detection with a Haar cascade (worked answer). Needs a webcam and a desktop (not Colab).
# A Haar cascade is classic, pre-CNN detection (2001): a slide of simple light/dark patterns over the picture at
# many sizes. Its minNeighbors setting merges overlapping hits, the job NMS does in chapter 6 (slide 9).

import os

import cv2

# the face model ships with OpenCV; load it ONCE, before the loop
face_cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml"))
if face_cascade.empty():
    raise SystemExit("could not load the face cascade from " + cv2.data.haarcascades)

video = cv2.VideoCapture(0)
if not video.isOpened():
    raise SystemExit("Cannot open the camera: is a webcam connected, and is no other program using it?")

while True:
    ret, frame = video.read()
    if not ret:
        break                                            # no frame: stop instead of crashing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)       # cascades work on gray pictures
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
