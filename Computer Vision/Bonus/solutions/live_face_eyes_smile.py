# USAGE
# python3 solutions/live_face_eyes_smile.py        (press q in the video window to quit)
#
# Bonus - faces, then eyes and a smile inside each face (worked answer). Needs a webcam and a desktop.
# Fixed from the old "project 1.py": the smile model path was broken ("cv2./data/..."), so it crashed on the first
# frame; the three models were reloaded on every frame; eyes and smiles were searched over the whole picture, so
# a sleeve or a door handle could become an "eye". Now each search runs only inside a face box.

import os

import cv2


def load(name):
    """One of OpenCV's bundled Haar cascades, or a clear message and exit."""
    cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name))
    if cascade.empty():
        raise SystemExit("could not load " + name + " from " + cv2.data.haarcascades)
    return cascade


face_cascade = load("haarcascade_frontalface_alt2.xml")  # loaded ONCE, before the loop
eye_cascade = load("haarcascade_eye.xml")
smile_cascade = load("haarcascade_smile.xml")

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
        top = gray[y:y + h // 2, x:x + w]                # eyes sit in the upper half of the face
        for (ex, ey, ew, eh) in eye_cascade.detectMultiScale(top, scaleFactor=1.1, minNeighbors=8):
            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 0, 0), 2)  # back to frame coords
        bottom = gray[y + h // 2:y + h, x:x + w]          # the mouth sits in the lower half
        for (sx, sy, sw, sh) in smile_cascade.detectMultiScale(bottom, scaleFactor=1.7, minNeighbors=22):
            cv2.rectangle(frame, (x + sx, y + h // 2 + sy), (x + sx + sw, y + h // 2 + sy + sh), (0, 0, 255), 2)
    cv2.imshow("faces, eyes, smiles", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
