import cv2
import os

# ------------------- Access your cam -------------------
vid = cv2.VideoCapture(0)
if not vid.isOpened():
    print("Cannot open camera")

while (True):
    ret, frame = vid.read()
    if ret:
        cascPath = os.path.dirname(cv2.__file__) + "/data/haarcascade_frontalface_alt2.xml"
        faceCascade = cv2.CascadeClassifier(cascPath)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # eye_cascade
        eye_cascade = cv2.CascadeClassifier(os.path.dirname(cv2.__file__) +'/data/haarcascade_eye.xml')
        eyes = eye_cascade.detectMultiScale(frame, scaleFactor = 1.2, minNeighbors = 4)
        for (x, y, w, h) in eyes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 5)
        #mouth_cascade
        mouth_cascade = cv2.CascadeClassifier(os.path.dirname(cv2.__file__) +'./data/haarcascade_smile.xml')
        mouth_rects = mouth_cascade.detectMultiScale(frame, 1.7, 35)
        for (x, y, w, h) in mouth_rects:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
        # faceCascade
        faces = faceCascade.detectMultiScale(gray,
                                             scaleFactor=1.1,
                                             minNeighbors=5,
                                             minSize=(60, 60))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imshow('video', frame)
        if cv2.waitKey(1) & 0xFF == ord(
                'q'):  # https://www.anycodings.com/1questions/5533958/how-cv2waitkey1-ampamp-0xff-ordq-works#:~:text=Answers%201%20%3A%20of%20How%20cv2.waitKey(1)%20%26%200xff%20%3D%3D%20ord(q)%20works
            break

vid.release()
cv2.destroyAllWindows()

