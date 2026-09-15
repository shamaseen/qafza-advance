import cv2
import datetime

# ------------------- Access your cam -------------------
vid = cv2.VideoCapture(0)
if not vid.isOpened():
    print("Cannot open camera")
    
while(True):
    ret, frame = vid.read()
    
    if ret:
        timestamp = datetime.datetime.now()
        ts = timestamp.strftime("%A %d %B %Y %I:%M:%S%p")
        cv2.putText(frame, ts, (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
        
        cv2.imshow('video', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): # https://www.anycodings.com/1questions/5533958/how-cv2waitkey1-ampamp-0xff-ordq-works#:~:text=Answers%201%20%3A%20of%20How%20cv2.waitKey(1)%20%26%200xff%20%3D%3D%20ord(q)%20works
            break
    
vid.release()
cv2.destroyAllWindows()


# ------------------- Save the video -------------------
vid = cv2.VideoCapture(0)
if (vid.isOpened() == False): 
    print("Error reading video file")

frame_width = int(vid.get(3))
frame_height = int(vid.get(4))
size = (frame_width, frame_height)

result = cv2.VideoWriter('OpenCV_video.mp4', #.avi
                          cv2.VideoWriter_fourcc(*'mp4v'), #*'XVID'
                          20, size) # Frames per second. In other words, how many frames do you want to display every second?

while(True):
    ret, frame = vid.read()
    if ret == True:
        result.write(frame)
        cv2.imshow('record', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
vid.release()
result.release()
cv2.destroyAllWindows()

# Try to present 2 videos at the same time. Gray with 300,300 shape and colored images -------------------
