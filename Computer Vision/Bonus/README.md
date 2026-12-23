# Computer Vision · Bonus: webcam and classic face detection

Optional scripts for students who want to try OpenCV on a live camera. They are **scripts, not notebooks**: they
open video windows, so run them on your own laptop with a webcam (Colab and remote Jupyter cannot open your
camera through OpenCV). Press **q** in a video window to stop it.

```bash
cd "Computer Vision/Bonus"
python3 einstein_face.py                 # start here: one photo, no camera needed
python3 live_detection.py                # your turn: add face detection to the live video
python3 solutions/live_detection.py      # the answer
```

Requirements: `pip install opencv-python` (the face models ship with it, in `cv2.data.haarcascades`).

| file | what it practises | starter -> answer |
|---|---|---|
| `einstein_face.py` | Haar face detection on one photo, with `argparse` (CV chapter 3) and `cv2.rectangle` | a worked demo: run it and read it |
| `access_cam.py` | `cv2.VideoCapture`, the read-show-wait loop, a timestamp with `putText`, recording with `VideoWriter`, then colour and gray windows side by side | parts 1-2 worked, part 3 yours -> `solutions/access_cam.py` |
| `live_detection.py` | the same face detection on every webcam frame | 2 TODOs -> `solutions/live_detection.py` |
| `live_face_eyes_smile.py` | eyes and a smile searched **inside** each face box (a crop is a slice, CV chapter 3) | 3 TODOs -> `solutions/live_face_eyes_smile.py` |

## Where this fits

Do it after **CV chapter 6**, the slide "Non-max suppression keeps the best box and deletes its duplicates"
(`../Chapter 6/slides/chapter_6.html`). A Haar cascade (Viola and Jones, 2001) is classic,
pre-CNN detection: it slides simple light/dark patterns over the picture at many sizes. Its `minNeighbors`
setting keeps a face only where several overlapping hits agree and merges them into one box, which is the job
NMS does for a CNN detector. Chapter 6's YOLO models find people far more reliably; a cascade runs on any laptop
with no download.

## Every loop follows the same pattern

```python
ret, frame = video.read()        # ret is False when no frame arrived
if not ret:
    break                        # stop cleanly instead of crashing on an empty frame
...
if cv2.waitKey(1) & 0xFF == ord("q"):
    break                        # waitKey(1) waits 1 ms for a key and lets the window redraw
```

Every script stops with a clear message if no camera can be opened.

## Changes in this version

- `project 1.py` crashed on its first frame (the smile model's path read `cv2./data/...`). It is now
  `solutions/live_face_eyes_smile.py`, with its starter: the three models are loaded once, not on every frame, and
  eyes and smiles are searched inside each face only.
- `project 2.py` was removed: it repeated `access_cam.py` part 3 (and opened the camera twice, so its two windows
  showed different frames). Git keeps the old version.
- `live_detection.py` had an answer but no starter; it has one now.

## Images

`images/EinsteinFace.jpeg` is listed in `../CREDITS.md`. `images/obama.png` is a second face to try
(`python3 einstein_face.py --image images/obama.png`; the cascade finds 1 face, box (178, 50, 140, 140)). It is
"President Barack Obama.jpg", an official White House photograph by Pete Souza (6 December 2012), **public domain**
as a work of the US federal government, from Wikimedia Commons
(https://commons.wikimedia.org/wiki/File:President_Barack_Obama.jpg), fetched at 500 x 624 with
`slides_kit/openimg.py --commons` (2026-12-19). It replaced an earlier file with no recorded source.
