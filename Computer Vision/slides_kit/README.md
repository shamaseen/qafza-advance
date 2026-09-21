# Computer Vision slides

Every chapter has a slide deck in its `slides/` folder, with step-by-step animated pictures
of the functions it teaches. Open the HTML file in a browser.

| chapter | deck | slides |
|---|---|---|
| 1 Introduction | `Chapter 1/slides/chapter_1.html` | 11 |
| 2 Fundamentals | `Chapter 2/slides/chapter_2.html` | 14 |
| 3 The OpenCV toolbox | `Chapter 3/slides/chapter_3.html` | 27 |
| 4 Image processing | `Chapter 4/slides/sessions_1_2.html`, `sessions_3_4.html` | 29, 13 |
| 5 CNNs | `Chapter 5/slides/chapter_5.html` | 39 |
| 6 Three tasks and an API | `Chapter 6/slides/chapter_6.html` | 15 |

Copy a chapter's whole `slides/` folder, not just the HTML: the pictures load from `images/`.

## The other courses built with this kit

`deeplearning/slides.html` (43 slides) and the six NLP decks use the same toolkit. An NLP
build adds this folder to `sys.path` through `NLP/slides_common.py`, which also carries a
plot box and a measured text wrapper; nothing in `draw.py` or `deck.py` is duplicated.

| chapter | deck | slides |
|---|---|---|
| NLP 1 Introduction to NLP | `NLP/Chapter 1/slides/chapter_1.html` | 17 |
| NLP 2 The NLP pipeline | `NLP/Chapter 2/slides/chapter_2.html` | 18 |
| NLP 3 Text representation | `NLP/Chapter 3/slides/chapter_3.html` | 19 |
| NLP 4 Text classification | `NLP/Chapter 4/slides/chapter_4.html` | 17 |
| NLP 5 Sequence models | `NLP/Chapter 5/slides/chapter_5.html` | 14 |
| NLP 6 Transformers | `NLP/Chapter 6/slides/chapter_6.html` | 21 |

Chapters 5 and 6 build in the `tf` conda environment (`~/anaconda3/envs/tf/bin/python
build.py`) because they need torch to hand tensors to NumPy. The Arabic figures need
Pillow built with **raqm** and `NotoNaskhArabic`, which `draw.py` exposes as the font
kinds `"ar"` and `"arb"`; every build that draws Arabic asserts raqm is present.

## The two helpers beside the kit

| file | what it is for |
|---|---|
| `solid.py` | real 3D: rotate, project, sort far-to-near, shade by the face normal. A volume can be turned rather than implied - `Chapter 5/slides/depth_gifs.py` uses it for the VGG16 stack. No new dependency; it draws into the same `Frame`. |
| `openimg.py` | a photograph from outside the course, legally: it searches Openverse (Creative Commons and public domain only), downloads one, and writes the required attribution into `CREDITS.md` beside it. Nothing is fetched without that line. |

```bash
python3 slides_kit/openimg.py "capybara" --licences cc0,pdm -n 5        # look
python3 slides_kit/openimg.py "capybara" --pick 2 --name capy --into "Chapter 5/slides/images"
```

## When a figure wants a renderer of its own

| | |
|---|---|
| `solid.py` | first choice for 3D. Same `Frame`, same palette, no dependency, and the build stays offline |
| **manim** | for a rendered 3D scene with depth-sorted transparency, in its own conda env: `conda create -n manim -c conda-forge manim`. `Chapter 5/slides/manim_conv3d.py` draws the numbers that `depth_gifs.manim_conv3d` computed and asserted. Rebuild with `python3 depth_gifs.py --manim`; without the env the committed `conv3d.mp4` is kept |
| **video, not GIF** | the same manim scene is 1.2 MB as mp4 and 20 MB as a GIF. `deck.vid(part, "x.mp4", say, poster=...)` autoplays muted and loops; the poster is what a printed deck shows |
| **Graphviz** | for a flow diagram on a slide: unlike mermaid, `rankdir=LR` rows keep a slide's shape. `Chapter 5/slides/build.py` writes the DOT from `transfer.json` and pipes it to `dot -Tpng`; without `dot` the committed `transfer_raw.png` is kept. With `rankdir=LR` the first cluster declared lands lowest |
| **visualkeras** | architecture diagrams from a real Keras model (`Chapter 5/slides/arch_models.py`, `tf` env). Use `sizing_mode="logarithmic"` - the default clips 4,096 and 1,000 to the same height. Labels go below the blocks, alternate ones a row lower, and blank lines must be `" "` (it measures `""` as 0 px). Keras 3 needs `layer.output_shape` put back on each layer |
| **real networks** | a script run once in the `tf` env saves arrays or JSON (`vgg_sees.npz`, `gradcam.npz`, `arch_models.json`, `transfer.json`); the ordinary build draws from them and needs no framework |
| **mermaid** | installed (`npm i -g @mermaid-js/mermaid-cli`, render with `-p puppeteer.json` pointing at the system Chrome). Good for README and architecture docs. **Not for these slides:** its layout engine owns the aspect ratio - the same flowchart came out 13:1 and then 0.33:1, and a 16:9 slide needs about 2.2:1 |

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
