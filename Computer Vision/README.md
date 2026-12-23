# Computer Vision

Six chapters, taught in this order with the deep learning lesson in the middle:

```
CV 1-4  ->  Deep learning (deeplearning/)  ->  CV 5-6
```

The course-wide map is in the repo's root `README.md`; picture credits are in `CREDITS.md` here.

## Chapters 1-4: count the 24 coins

One question runs through chapters 1 to 4: how many coins are on `Chapter 4/coins.jpg` (`skimage.data.coins()`,
24 coins)? Every deck opens with the same strip of seven boxes, "you are here" lit, and chapter 4 assembles it:

```
imread -> gray -> GaussianBlur 7x7 -> adaptiveThreshold (101, C=-5) -> MORPH_OPEN 7x7 -> findContours -> area > 500 px -> 24
```

The numbers are computed and asserted once, in `slides_kit/courses/cv/ch1/spine.py` (Otsu's single threshold, 103,
glues the bright corner of the table to the coins: that is why the counter thresholds adaptively). The edge route
(Canny, dilate, contours) finds the same 24 centres.

| Ch | Deck | Practice | Tasks | Adds / leaves for the next |
|---|---|---|---|---|
| 1 | `Chapter 1/slides/chapter_1.html` | - | `tasks/chapter_1/` | acquire, process, understand; four questions; real uses / what one pixel holds |
| 2 | `Chapter 2/slides/chapter_2.html` | - | `tasks/chapter_2/` | an image is an H x W x 3 NumPy array of bytes in B, G, R order; colour spaces / we cannot change it yet |
| 3 | `Chapter 3/slides/chapter_3.html` | `Chapter 3/chapter_3.ipynb`, `session 1-3/*.py` | `tasks/chapter_3/` | read, show, save, draw, move, mask / a mask drawn by hand covers one coin, not 24 |
| 4 | `Chapter 4/slides/sessions_1_2.html`, `sessions_3_4.html` | `Chapter 4/chapter_4.ipynb`, `session 1-4/*.py`, `practice/` | `tasks/chapter_4/` | blur, threshold, clean, edges, contours: 24; a price tag flattened by a perspective warp / every number was chosen by hand |

The two notebooks tell one story each, with inline pictures (no `cv2.imshow`, so they run in Jupyter, VS Code and
Colab): chapter 3 changes the numbers (read, draw, move, mask); chapter 4 counts the 24 coins and then flattens a
Souq Amman price tag, the skill the final project's tag scanner needs. Their Reference sections hold the full
argument tables the slides cut to three rows. The session scripts stay as they were taught (argparse, windows).

## Chapters 5 and 6

After the deep learning lesson. Each chapter has its own README: `Chapter 5/README.md` (CNNs, three notebooks) and
`Chapter 6/README.md` (classification, detection and segmentation on one dataset, served by an API).
