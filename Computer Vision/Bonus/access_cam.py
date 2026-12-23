# USAGE
# python3 access_cam.py        (press q in a video window to move on)
#
# Bonus - your webcam with OpenCV. Needs a webcam and a desktop (not Colab).
# Parts 1 and 2 are worked for you: run them and read them. Part 3 is yours. Answer: solutions/access_cam.py

import datetime

import cv2


def open_camera():
    """The first camera on this computer, or a clear message and exit."""
    vid = cv2.VideoCapture(0)
    if not vid.isOpened():
        raise SystemExit("Cannot open the camera: is a webcam connected, and is no other program using it?")
    return vid


# ------------------- 1. Show the video, with a timestamp -------------------
vid = open_camera()
while True:
    ret, frame = vid.read()                              # ret is False when no frame arrived
    if not ret:
        break                                            # camera unplugged or stream ended
    ts = datetime.datetime.now().strftime("%A %d %B %Y %I:%M:%S%p")
    cv2.putText(frame, ts, (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
    cv2.imshow("video", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):                # wait 1 ms for a key; q quits
        break
vid.release()
cv2.destroyAllWindows()

# ------------------- 2. Save the video -------------------
vid = open_camera()
size = (int(vid.get(cv2.CAP_PROP_FRAME_WIDTH)), int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT)))
result = cv2.VideoWriter("OpenCV_video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, size)   # 20 frames per second
while True:
    ret, frame = vid.read()
    if not ret:
        break
    result.write(frame)                                  # one frame into the file
    cv2.imshow("record", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
vid.release()
result.release()                                         # closes the file so players can open it
cv2.destroyAllWindows()

# ------------------- 3. Two windows: colour, and gray at 300 x 300 -------------------
vid = open_camera()
while True:
    ret, frame = vid.read()
    if not ret:
        break
    cv2.imshow("color", frame)
    # TODO: show a second window "gray": the same frame in gray, resized to exactly 300 x 300
    # hint: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), then cv2.resize(gray, (300, 300))
    # hint: read ONE frame per loop and use it for both windows, so they show the same moment
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
vid.release()
cv2.destroyAllWindows()
