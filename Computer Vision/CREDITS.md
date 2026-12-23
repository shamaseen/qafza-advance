# Picture credits, Computer Vision

Every photograph the course ships, and what is known about where it came from. Figures are
not listed: they are computed by the build from these photographs, from `skimage.data` or
from a trained model.

New photographs are fetched with `slides_kit/openimg.py`, which records the licence in a
`CREDITS.md` beside the file. See the `slides-images` skill for the rules.

## Fetched under a licence

| file | source | licence |
|---|---|---|
| `Chapter 5/slides/photos/street.jpg` (no longer on a slide) | rawpixel, via Openverse | CC0 |
| `Chapter 5/slides/photos/typical_cnn.png` | Wikimedia Commons, Aphex34 | CC BY-SA 4.0 |
| `Chapter 5/slides/photos/conv_layer.png` | Wikimedia Commons, Aphex34 | CC BY-SA 4.0 |
| `Chapter 5/slides/photos/max_pooling.png` | Wikimedia Commons, Aphex34 | CC BY-SA 4.0 |
| `Chapter 5/slides/photos/conv_same_padding.gif`, `conv_strides.gif` | Wikimedia Commons, Dumoulin and Visin | MIT |
| `Chapter 3/session 3/images/nature.jpeg`, `Chapter 4/session 1/images/nature.jpg` (also CV 5's running photograph: every `*_capy*` figure in `Chapter 5/slides/images/`) | two capybaras in water, by lrodriguez20765, via Openverse | **CC0** |
| `Bonus/images/obama.png` (a second face for `Bonus/einstein_face.py --image`) | "President Barack Obama.jpg", official White House photo by Pete Souza, via Wikimedia Commons (https://commons.wikimedia.org/wiki/File:President_Barack_Obama.jpg) | **public domain** (work of the US federal government) |
| `Chapter 4/coins.jpg`, `Chapter 4/practice/images/coins.jpg`, `Chapter 4/project/coins.jpg` | `skimage.data.coins()` - 24 separated coins | **no known copyright restrictions** |
| `Chapter 3/session 2/images/portrait.jpg`, `Chapter 3/session 3/images/portrait.jpg` | `skimage.data.astronaut()`, cropped to the face - NASA | **public domain** |
| `Chapter 1/slides/photos/street_tokyo.jpg` (CV 1, transport: people detection) | rawpixel, via Openverse | CC0 |
| `Chapter 1/slides/photos/qr_signs.jpg` (CV 1, retail: QR codes; cropped) | Khronos-dolls, Wikimedia Commons, via Openverse | CC0 |

The photographs and known diagrams of each deck, with author, address, licence and changes, are in
`Chapter 1/slides/photos/CREDITS.md` to `Chapter 6/slides/photos/CREDITS.md` (one file per chapter, moved with its deck).

## Used with attribution, licence not verified

Supplied by the course author and shown in an earlier version of the CV 5 deck. Neither states a licence
that grants reuse, so both are marked here: seek permission before publishing this deck
outside the course, or swap in the licensed equivalent noted beside each.

| file | what it is | where it was shown | the licensed alternative |
|---|---|---|---|
| `Chapter 5/slides/photos/sent_cnn_sheet.jpg` | a one-page CNN summary from a LinkedIn post | `sheet_full.png` (whole) and `sheet_map.png` (mapped to the slides) | `usual_drawings.png` (Aphex34, CC BY-SA 4.0) |
| `Chapter 5/slides/photos/sent_blocks_figure.jpg` | a paper figure: per-block feature maps, concatenated | a small panel on `blocks_concat.png`, credited as the figure it was modelled on | `blocks_concat.png` itself, computed from our own VGG16 |

Since 2026-12-19 the CV 5 deck shows neither; the two files are only kept in `photos/`.

## A dataset, shown with its credit (Chapter 6)

| picture | used by | terms |
|---|---|---|
| PASCAL VOC 2012 photos and masks (`Chapter 6/data/VOCdevkit/VOC2012`, downloaded by `00_dataset_prep.ipynb`, not in the repo): the running photo `2007_000129` and two validation photos on the classifier-miss slide | `Chapter 6/slides`: `photo_three_*.png`, `void_real.png`, `head_*.png`, `localise_*.png`, `yolo_*.png`, `two_stage_*.png`, `nms_real_*.png`, `det_fail.png`, `encdec_*.png`, `sem_inst.png`, `seg_fail.png`, `cls_miss.png` | the VOC images come from Flickr under their owners' terms and are distributed for research and teaching by the PASCAL VOC project (Everingham et al.); credited "PASCAL VOC 2012" on each figure. Seek permission before publishing the deck outside the course |
| one PASCAL VOC 2012 validation photo (the first in `ImageSets/Segmentation/val.txt` with three whole people) and its annotated boxes | `Chapter 5/slides/images/k_detect.png` (CV 5's bridge to detection) | as above; credited "PASCAL VOC 2012" on the slide |

## Loaded from a library, licence stated by the library

These are not in the repo; the build calls `skimage.data` and the licence is in each
function's docstring.

| picture | used by | licence |
|---|---|---|
| `retina()` | `applications.png`; CV 1 `app_health.png` | CC0, Wikimedia (Häggström 2014) |
| `immunohistochemistry()` | `applications.png` | no known copyright restrictions (CMMI) |
| `lfw_subset()` | `applications.png` | LFW, research use |
| `camera()` | `filters_named.png`; CV 4 sessions 3-4 `auto_canny.png` | CC0 (Lav Varshney) |
| `rocket()` | CV 4 sessions 3-4 `auto_canny.png` | public domain (SpaceX) |
| `text()` | CV 4 sessions 1-2 `page_shadow.png` (the shadow is computed by the build and said on the slide) | public domain |
| `chelsea()` | `pipeline.mp4` | CC0 (Stefan van der Walt) |

## Provenance unknown - to be replaced

The three subjects the course is built on (the portrait, the coins and the capybaras) were replaced with the licensed
photographs above. No deck shows the files below any more: since 2026-12-19 the slides use `coins.jpg` or a `skimage.data`
picture in their place.

| file | what it shows | where it is still used |
|---|---|---|
| `Chapter 4/session 2/images/book.jpeg` | a book page in uneven light | session scripts |
| `Chapter 4/session 2/images/image.png` | letter dice, "BLACK WHITE" | session scripts |
| `Chapter 4/session 2/images/coins01.png` | seven coins on white | session scripts; CV task 4.2 suggests it |
| `Chapter 4/session 1/images/car.png` | a car with a number plate | session scripts |
| `Chapter 4/session 3/images/clonazepam_1mg.png`, `coins02.png`, `Chapter 4/session 4/images/coins.png` | a pill; coins on white | session scripts; CV task 4.2 suggests the coins |
| `Chapter 4/session 4/images/image_0003.jpg`, `image_0023.jpg`, `image_0030.jpg` | Caltech-101 crops | session scripts |
| `Bonus/images/EinsteinFace.jpeg` | a portrait | the bonus face script |
| `Chapter 4/practice/images/Invoice1.jpeg`, `milstein-backing.jpeg` | documents | Chapter 4 practice scripts; CV task 4.4 (`milstein-backing.jpeg`) |

The session and practice scripts themselves still read these files; the chapter 3 and chapter 4 notebooks use only
the licensed photographs.
