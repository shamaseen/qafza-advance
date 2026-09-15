import cv2
import datetime
import imutils

# ------------------- Access your cam -------------------
vid = cv2.VideoCapture(0)
vid = cv2.VideoCapture(0)
if not vid.isOpened():
    print("Cannot open camera")

while(True):
    ret, frame = vid.read()
    re2t, frame2 = vid.read()
    if ret:
        frame = imutils.resize(frame, width=300)
        frame=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        cv2.imshow('video', frame)
        cv2.imshow('video2', frame2)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

vid.release()
cv2.destroyAllWindows()
