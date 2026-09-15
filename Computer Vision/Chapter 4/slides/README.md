# Chapter 4 slides

Two decks with animated, step-by-step pictures of every function in the sessions.
Open either file in a browser.

| deck | covers | slides |
|---|---|---|
| `sessions_1_2.html` | morphology, blurring and sharpening, colour spaces, thresholding, adaptive threshold | 27 |
| `sessions_3_4.html` | Sobel and Scharr, magnitude and orientation, the five steps inside Canny, auto_canny, findContours | 14 |

Every picture was made by running the same OpenCV call the session script runs, on the
session's own images. Where a slide takes a function apart — the steps inside `cv2.Canny`,
the window of an adaptive threshold — the hand-built version was checked against OpenCV's
own answer before it was drawn.

## Keys

| key | does |
|---|---|
| → or space | next slide |
| ← | previous |
| 1 – 5 | jump to that part |
| g | every slide at once; click one to open it |
| f | fullscreen |
| p | print, one slide per page |
| **d** | **draw on the slide** with a mouse, pen or finger (again, or Esc, to stop) |
| **b** | **blank whiteboard** over the current slide |
| 1 – 5 while drawing | pick a colour |
| e | eraser |
| z | undo the last stroke |
| c | clear this page |
| ? | show all keys |

The whiteboard works like the one in the `free_Training` decks. Each slide keeps its own
drawing as you move back and forth; nothing is saved, so reloading clears it.

## Changing a picture

The pictures come from the scripts in `make_visuals/`. They need OpenCV, NumPy and Pillow,
and write straight into `images/`:

```bash
cd make_visuals
python3 group_morph.py      # erode, dilate, open/close, gradient, tophat/blackhat
python3 group_blur.py       # average, Gaussian, median, bilateral
python3 group_colour.py     # BGR, HSV, L*a*b*
python3 group_threshold.py  # threshold flags, Otsu, adaptive
python3 group_edges.py      # Sobel, orientation, Canny, auto_canny
```

The drawing helpers are shared with the other chapters, in `../../slides_kit/draw.py`. The
fonts are STIX and DejaVu Sans Mono from the system; on another machine, change the paths
at the top of that file.
