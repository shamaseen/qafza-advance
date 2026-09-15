# Computer Vision — Tasks

Tasks for every chapter, **23 in all**. Each one is a script with the steps
already written as comments: open it, fill in the TODOs, run it. The worked
answer sits next to it in `solutions/`.

```bash
cd "Computer Vision/tasks/chapter_3"
python3 task1_image_basics.py              # your turn
python3 solutions/task1_image_basics.py    # the answer
```

Every starter runs as it stands — it loads what it needs and stops — so you can
check your setup before writing a line. Most solutions end with an `assert`
that fails loudly if the answer is wrong.

Requirements: `pip install opencv-python imutils numpy`. Chapter 5's tasks 1
and 4 also need `tensorflow`; Chapter 6's task 4 needs
`fastapi uvicorn python-multipart httpx`.

---

## Chapter 1 — Introduction to computer vision

| | task | what you build |
|---|---|---|
| 1 | `task1_three_steps.py` | acquire, process, understand — ending with *"I can see 12 objects"* (add `--camera` for a webcam) |
| 2 | `task2_processing_vs_vision.py` | three operations that return an image, three that return information, side by side |
| 3 | `task3_four_branches.py` | classification, detection, segmentation and tracking, all on the same coins photo |

## Chapter 2 — Computer vision fundamentals

| | task | what you build |
|---|---|---|
| 1 | `task1_image_is_numbers.py` | pictures made from NumPy alone; why PNG keeps every number and JPEG does not |
| 2 | `task2_pixels_bgr.py` | one pixel, three numbers — and the BGR trap, met on purpose |
| 3 | `task3_channels_grayscale.py` | why grayscale is `0.299R + 0.587G + 0.114B` and not the average (off by up to 46) |
| 4 | `task4_hsv_colour.py` | isolate a colour; dim the lights to 40% and a BGR range finds **0%** of it while a hue range still finds **99%** |

## Chapter 3 — The OpenCV toolbox

| | task | what you build |
|---|---|---|
| 1 | `task1_image_basics.py` | shape, pixels, crop, draw, resize, flip, rotate, translate, save |
| 2 | `task2_channels_masking.py` | split and merge, `cv2.add` vs `+`, circular masks, a watermark |
| 3 | `task3_drawing_text.py` | a labelled scene with a centred title — `(x, y)` for drawing, `[y, x]` for reading back |
| 4 | `task4_quadrants.py` | four real quarters, and the swapped-axes mistake that still stacks back into the picture |

## Chapter 4 — Image processing

| | task | what you build |
|---|---|---|
| 1 | `task1_threshold_morphology.py` | simple, Otsu and adaptive thresholds; opening, closing, gradient |
| 2 | `task2_edges_coins.py` | Sobel, Canny, `auto_canny`, contours — count the coins |
| 3 | `task3_blur_noise.py` | five blurs against two noises, scored by PSNR: the median wins one and loses the other |
| 4 | `task4_document_scanner.py` | find a page's four corners and warp it flat, like a phone scanner |

## Chapter 5 — CNNs

| | task | what you build |
|---|---|---|
| 1 | `task1_cnn_fashion_mnist.py` | the chapter's CNN on Fashion-MNIST *(tensorflow)* |
| 2 | `task2_convolution_by_hand.py` | a convolution in NumPy that matches `cv2.filter2D` to within 2×10⁻¹³, and the output-size rule |
| 3 | `task3_pooling_and_parameters.py` | max and average pooling by hand, and every parameter of the chapter's CNN — landing on **1,413,834** |
| 4 | `task4_transfer_learning_resnet50.py` | ResNet50 on CIFAR-10: train the head, then fine-tune `conv5` *(tensorflow)* |

## Chapter 6 — Classification, detection, segmentation, serving

| | task | what you build |
|---|---|---|
| 1 | `task1_masks_boxes_counts.py` | a yes/no flag, boxes and a count, all from instance masks — and why a semantic mask cannot count |
| 2 | `task2_iou_nms.py` | IoU and non-max suppression by hand, checked against `cv2.dnn.NMSBoxes` on 300 scenes |
| 3 | `task3_metrics_baselines.py` | accuracy, precision, recall, MAE, IoU and Dice next to the do-nothing baseline |
| 4 | `task4_fastapi_service.py` | a FastAPI service with `/count` and `/detect`, tested without starting a server |

Chapter 6's own notebooks run PyTorch and YOLO on PASCAL VOC. These tasks work
the same ideas with NumPy and OpenCV, so they run on any laptop in seconds.

---

## The images travel with the scripts

Each script finds its picture by **walking up from its own location**, so it
runs from any folder. If the course folder is not there at all — you copied
one file to another laptop, or into Colab — it fetches a stand-in from
[OpenCV's own sample data](https://github.com/opencv/opencv/tree/master/samples/data)
into an `images/` folder next to the script, once.

| course image | stand-in if it is missing |
|---|---|
| `Chapter 3/session 2/images/jp.png`, `session 3/images/elon.jpg`, `Chapter 4/session 1/images/nature.jpg`, `car.png` | `fruits.jpg` |
| `Chapter 3/session 3/images/OpenCV_Logo.png` | `opencv-logo.png` |
| `Chapter 4/session 2/images/book.jpeg` | `sudoku.png` — the classic uneven-lighting page |
| `Chapter 4/coins.jpg` | `smarties.png` — round objects on a plain ground |
| `Chapter 4/session 1/images/qafza_noise.png` | **drawn by the script** — no download |
| `Chapter 4/practice/images/milstein-backing.jpeg` | **drawn by the script** — a page photographed at an angle |

Chapter 2 task 1, Chapter 3 task 3, Chapter 5 task 3 and all of Chapter 6
need no image at all. You can always point at your own picture: `--image path/to/photo.jpg`.

One thing to expect on the coins stand-in: the coins in `coins.jpg` never touch,
so the pipeline counts all **12**. Some sweets in `smarties.png` do touch, and
each touching pair becomes a single contour — expect a count below the real
number, and a few radii about twice the size of the rest. That is not a bug in
your code; it is the limit of counting by contours, and the reason Chapter 6
moves on to instance segmentation.
