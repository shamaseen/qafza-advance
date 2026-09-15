# Chapter 6 — one dataset, three tasks, one API

The capstone. Every chapter so far did one thing at a time; this one makes a point
that needs all of them at once:

> **Classification, detection and segmentation are three views of the same labels.**

We take a *segmentation* dataset — masks and nothing else — and derive the rest:

| from the mask | we get | task |
|---|---|---|
| are any pixels a person? | a yes/no flag | classification |
| the extent of each person's pixels | a box, and a count | detection |
| the pixels themselves | the mask | segmentation |

Nothing is annotated twice.

**Slides:** `slides/chapter_6.html` walks through the ideas with animations -- boxes from
masks, IoU, non-max suppression, Dice and the API -- and has a whiteboard (press `d`).

## Run in order

| | notebook | what it does |
|---|---|---|
| 0 | `00_dataset_prep.ipynb` | download VOC, derive all three label sets, check them |
| 1 | `01_classification.ipynb` | is there a person? |
| 2 | `02_detection.ipynb` | find the people, and count them |
| 3 | `03_segmentation.ipynb` | which pixels are a person? |
| 4 | `04_serving_fastapi.ipynb` | all six models behind one API |

`chapter6_data.py` holds the shared plumbing the notebooks import — the mask logic,
the exporters and the dataset classes. It is a real module, not generated, so you can
read it before running anything.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics fastapi uvicorn python-multipart nest_asyncio requests opencv-python matplotlib
jupyter notebook 00_dataset_prep.ipynb
```

## The dataset

**PASCAL VOC 2012**, segmentation subset: 1,464 train / 1,449 val. About 2 GB, and it
downloads once.

It was chosen over Penn-Fudan — the dataset the torchvision tutorial uses — for one
reason: Penn-Fudan has a person in *every* image, so its classification task would
have no negatives and they would have to be manufactured. VOC has images with people
and images without, so all three tasks come from one source honestly.

Two mask files per image do all the work:

| file | pixel value means |
|---|---|
| `SegmentationObject` | which **instance** — 1, 2, 3… |
| `SegmentationClass` | which **class** — person is **15** |

and in both, **255 is void** — the pale border VOC paints around every object. It is
not a class and not background, and counting it as either is the standard way to get
this wrong. `person_instance_masks()` excludes it from the vote.

### It checks itself

VOC also ships a plain list of which images contain a person, at
`ImageSets/Main/person_{train,val}.txt`. Nothing trains on it. `00` compares the
labels derived from masks against that file and prints the agreement rate — so a wrong
class index or mishandled void border shows up immediately instead of silently
training the wrong model.

## Two models per task, one of them YOLO

| task | YOLO | torchvision | scored on |
|---|---|---|---|
| classification | `yolo26n-cls` | ResNet18, fine-tuned | accuracy + confusion matrix |
| detection | `yolo26n` | Faster R-CNN | mAP@50 and **count MAE** |
| segmentation | `yolo26n-seg` | DeepLabV3-MobileNetV3 | IoU / Dice |

Notebook 3 carries the distinction worth the chapter's time: YOLO does **instance**
segmentation (which person), DeepLabV3 does **semantic** (person or not, per pixel).
The same mask trains both, and only one of them can count.

Every task also prints a **do-nothing baseline** — always guess the common class,
always predict zero people, always say "no person" — because on imbalanced data those
score deceptively well and a model that cannot beat them has learned nothing.

### Training budget

Deliberately tiny: a couple of minutes per model, so all six fit in a class. **The
metrics will be mediocre and are labelled as such.** Every run has an obvious knob —
`epochs`, `imgsz`, `LIMIT`, or a larger variant like `yolo26s` — and the notebooks say
where.

## Part 2 — the API

One FastAPI app, an endpoint per task:

| endpoint | returns |
|---|---|
| `POST /classify` | `{person, confidence}` |
| `POST /detect` | `{count, boxes, scores}` |
| `POST /segment` | `{coverage, instances, mask_png}` |
| `GET /health` | which models loaded, and on which device |

Each takes `?model=yolo` or `?model=torch`, so the comparison from part 1 is exposed
through the API rather than hidden. The mask comes back as base64 PNG, because JSON
cannot carry binary. `instances` is `null` for the semantic model — it genuinely
cannot count, and saying so is better than inventing a number.

The notebook runs the server on a background thread with `nest_asyncio`, calls its own
endpoints, draws the JSON that comes back, and shuts down cleanly at the end.

## A note on the GPU

`pick_device()` does not trust `torch.cuda.is_available()` on its own. On a very new
card that returns `True` for a GPU the installed wheel was never compiled for, and the
failure only appears later as *"no kernel image is available for execution"*. It
launches a real kernel instead and falls back to CPU with a plain message. RTX
50-series (Blackwell, sm_120) needs a recent wheel — the nightly index is commented
into the install cell in `00` if the stable one falls back.
