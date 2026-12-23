# USAGE
# python3 live_face_eyes_smile.py        (press q in the video window to quit)
#
# Bonus - faces, then eyes and a smile inside each face. Needs a webcam and a desktop (not Colab).
# The face part works as it stands (it is live_detection.py's answer). Add the eyes and the smile.
# Answer: solutions/live_face_eyes_smile.py

import os

import cv2


def load(name):
    """One of OpenCV's bundled Haar cascades, or a clear message and exit."""
    cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name))
    if cascade.empty():
        raise SystemExit("could not load " + name + " from " + cv2.data.haarcascades)
    return cascade


face_cascade = load("haarcascade_frontalface_alt2.xml")  # loaded ONCE, before the loop
# TODO 1: load "haarcascade_eye.xml" and "haarcascade_smile.xml" the same way

video = cv2.VideoCapture(0)
if not video.isOpened():
    raise SystemExit("Cannot open the camera: is a webcam connected, and is no other program using it?")

while True:
    ret, frame = video.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for (x, y, w, h) in face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # TODO 2: search for eyes only in the upper half of this face, and draw them in blue
        # hint: top = gray[y:y + h // 2, x:x + w]; eye_cascade.detectMultiScale(top, scaleFactor=1.1, minNeighbors=8)
        # hint: the eye boxes are relative to `top`: add x and y to draw them on the frame
        # TODO 3: search for a smile only in the lower half, and draw it in red
        # hint: bottom = gray[y + h // 2:y + h, x:x + w]; smiles need strict settings: scaleFactor=1.7, minNeighbors=22
    cv2.imshow("faces, eyes, smiles", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
