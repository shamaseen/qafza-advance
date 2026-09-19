# Computer Vision slides

Every chapter has a slide deck in its `slides/` folder, with step-by-step animated pictures
of the functions it teaches. Open the HTML file in a browser.

| chapter | deck | slides |
|---|---|---|
| 1 Introduction | `Chapter 1/slides/chapter_1.html` | 11 |
| 2 Fundamentals | `Chapter 2/slides/chapter_2.html` | 14 |
| 3 The OpenCV toolbox | `Chapter 3/slides/chapter_3.html` | 27 |
| 4 Image processing | `Chapter 4/slides/sessions_1_2.html`, `sessions_3_4.html` | 29, 13 |
| 5 CNNs | `Chapter 5/slides/chapter_5.html` | 29 |
| 6 Three tasks and an API | `Chapter 6/slides/chapter_6.html` | 15 |

Copy a chapter's whole `slides/` folder, not just the HTML: the pictures load from `images/`.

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

The whiteboard is the same one as in the `free_Training` decks. Each slide keeps its own
drawing; nothing is saved, so reloading clears it.

## How the decks are made

This folder is shared by every chapter:

- `deck_template.html` — the page: look, keys and whiteboard
- `deck.py` — builds a deck from a list of slides, and checks that every picture exists and every contents link lands on its part
- `draw.py` — the drawing and GIF helpers the pictures are made with

Each chapter rebuilds its pictures and deck with one command (OpenCV, NumPy and Pillow;
Chapter 3 also needs `imutils`):

```bash
cd "Chapter 1/slides" && python3 build.py        # same for Chapters 2, 3, 5 and 6
cd "Chapter 4/slides/make_visuals" && python3 group_threshold.py   # Chapter 4: one script per group
```

Every animation runs the real OpenCV call on the course's own images. Where a picture takes
a function apart by hand — the steps inside Canny, a convolution, non-max suppression — the
build checks the hand-made version against OpenCV before drawing it. Chapter 6 uses drawn
scenes instead of PASCAL VOC, which is a 2 GB download, but every number on them is computed.
