# Chapter 6 — one dataset, three tasks, one API

> **Course order:** CV 1-4 → Deep learning (`deeplearning/`) → CV 5 → **CV 6** → NLP 1-6 → GenAI 1-2 → Final Project.
> Chapter 5 built a CNN that says *what* is in a photo and re-headed a trained one (transfer learning, step 1).
> This chapter asks *where*, *how many* and *which pixels*, then serves the models. Next: NLP chapter 1, text.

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

**Slides:** `slides/chapter_6.html` (50 slides, speaker notes on every one: `n` shows them; `d` opens the whiteboard). Five
parts - one dataset; is there a person; where and how many; which pixels; serving - around one running photo, VOC val
`2007_000129` (the same photo notebooks 02-04 use for their demos), with how a classifier head, YOLO, Faster R-CNN and
an encoder-decoder work, precision/recall and mAP worked on that photo, and every result against its
baseline.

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
| classification | `yolo26n-cls` | ResNet18, new head on a frozen backbone | accuracy + confusion matrix |
| detection | `yolo26n` | Faster R-CNN | mAP@50 and **count MAE** |
| segmentation | `yolo26n-seg` | DeepLabV3-MobileNetV3 | IoU / Dice |

Notebook 3 carries the distinction worth the chapter's time: YOLO does **instance**
segmentation (which person), DeepLabV3 does **semantic** (person or not, per pixel).
The same mask trains both, and only one of them can count.

Every task also prints a **baseline** — always guess the common class (the majority-class baseline),
always predict zero people, always say "no person" — because on imbalanced data those
score deceptively well and a model that cannot beat them has learned nothing.

### The real results (printed by the notebooks)

| task | model | score | baseline |
|---|---|---|---|
| classification (1,449 val photos) | YOLO26n-cls | 89.44% accuracy | always "no person": 69.22% |
| | ResNet18, new head | 88.20% accuracy (precision 89.4%, recall 70.0%) | |
| detection (all val photos) | YOLO26n | mAP@50 0.439, mAP@50-95 0.223 | |
| counting (first 120 val photos, conf 0.5) | YOLO26n | count MAE 0.57, exactly right 67% | always 0: MAE 0.85 |
| | Faster R-CNN | count MAE 0.73, exactly right 48% | |
| counting, each detector at its own threshold | YOLO26n, 0.35 | count MAE 0.60, exactly right 69.2% | |
| | Faster R-CNN, 0.75 | count MAE 0.39, exactly right 72.5% | |
| segmentation (200 val photos) | DeepLabV3 | IoU 0.543, Dice 0.704, pixel accuracy 0.965 | always "no person": pixel accuracy 0.936, IoU 0 |
| | YOLO26n-seg | IoU 0.548, Dice 0.708, pixel accuracy 0.969; mask mAP@50 0.303 (all val photos) | |

"YOLO26n counts better" is true only at the threshold 0.5. Notebook 02 chooses each detector's threshold on 120 other photos
(121 to 240) and tests it on the first 120: there Faster R-CNN counts better. The segmentation scores leave out VOC's
unsure border (pixels marked 255), as VOC's own rule says.

The ResNet18 head trains 1,026 of 11.2 million weights: it is chapter 5's transfer learning step 1 (feature
extraction), not fine-tuning. Its misses are small people: the median person covers 2.3% of a missed photo
against 16.8% of a found one (`slides_kit/courses/cv/ch6/measure.py` re-runs the saved head to measure this).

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
