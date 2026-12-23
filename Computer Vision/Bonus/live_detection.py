# USAGE
# python3 live_detection.py        (press q in the video window to quit)
#
# Bonus - live face detection with a Haar cascade. Needs a webcam and a desktop (not Colab).
# As it stands this shows your webcam; add the two TODOs and it draws a box on every face.
# Answer: solutions/live_detection.py. Try einstein_face.py first: the same calls on one photo.

import os

import cv2

# TODO 1: load the face model ONCE, before the loop
# hint: cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml"))
# hint: .empty() is True when the file was not found - stop with a message then

video = cv2.VideoCapture(0)
if not video.isOpened():
    raise SystemExit("Cannot open the camera: is a webcam connected, and is no other program using it?")

while True:
    ret, frame = video.read()
    if not ret:
        break                                            # no frame: stop instead of crashing
    # TODO 2: find the faces in a gray copy and draw a green box around each
    # hint: faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    # hint: each face is (x, y, w, h); cv2.rectangle needs the corners (x, y) and (x + w, y + h)
    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
