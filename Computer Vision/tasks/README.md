# Computer Vision: tasks

**23 tasks** for the six chapters. **A task has the same form as its chapter:**

| chapters | the chapter teaches with | the tasks are |
|---|---|---|
| 1, 2 | slides only | **Word documents** (7): pencil and calculator, no code |
| 3, 4 | Python files (`session 1/*.py`, ...) | **Python files** (8) |
| 5, 6 | notebooks | **Jupyter notebooks** (8) |

Optional webcam scripts are in `../Bonus/`. Many tasks use the same photo, the **24 coins** of `Chapter 4/coins.jpg`; some use the
**Final Project's shirt photos** (`Final Project/starter/data/shirts/`).

Course order: **CV 1-4 → deep learning → CV 5-6 → NLP → GenAI → Final Project.** Do a chapter's tasks after its deck.

## How a task works

Every task has two files with the same name: **your copy** in `chapter_N/`, and the worked answer in `chapter_N/solutions/`.

- **Word (chapters 1, 2).** Open the file in Word, Google Docs or LibreOffice, or print it. Fill the tables, colour the squares and
  write on the lines. The answers are green in the solution file.
- **Python files (chapters 3, 4).** Run them in a terminal on your laptop. Write your code where you see `YOUR_CODE`, and your
  sentences, between quotes, where you see `YOUR_TEXT`. Then run the file again: it checks your step and goes on until the next
  gap. `name 'YOUR_CODE' is not defined` only means that you reached a gap. The pictures open in windows: press a key, or close
  the window, to go on.

```bash
cd "Computer Vision/tasks/chapter_3"
python3 task1_image_basics.py              # your copy
python3 solutions/task1_image_basics.py    # the worked answer
```

- **Notebooks (chapters 5, 6).** Open them in Jupyter or VS Code and run the cells from the top. The gaps are the same, and the
  cell under each gap checks your answer. The first code cell installs what is missing.

Keep the files inside the course folder: they find the course pictures by walking up from their own folder.

---

## Chapter 1: Introduction to computer vision

| | task | what you do |
|---|---|---|
| 1 | `task1_three_steps.docx` | count the coins, find a coin in a table of numbers, name the steps acquire, process and understand, and see what too much blur does |
| 2 | `task2_processing_vs_vision.docx` | sort eight jobs: does a picture come out, or an answer? Then put the steps for hiding faces in order |
| 3 | `task3_four_branches.docx` | classify, detect, segment or track? Count a mask where two coins touch, and learn a threshold from 8 examples by hand |

## Chapter 2: Computer vision fundamentals

| | task | what you do |
|---|---|---|
| 1 | `task1_image_is_numbers.docx` | draw a picture from its numbers, read `image[y, x]` in a table, count the numbers of a photo |
| 2 | `task2_pixels_bgr.docx` | name colours from B, G, R, explain why a red shirt turns blue, and find the pixel that is really red |
| 3 | `task3_channels_grayscale.docx` | tell the channels of a shirt apart, calculate gray by hand, and see two colours become the same gray |
| 4 | `task4_hsv_colour.docx` | see which number stays when the light falls, and decide pixel by pixel what `cv2.inRange` does |

## Chapter 3: The OpenCV toolbox

These are Python files, like the session files of the chapter.

| | task | what you do | practises (deck *The OpenCV Toolbox*, `Chapter 3/slides/chapter_3.html`) |
|---|---|---|---|
| 1 | `task1_image_basics.py` | argparse, shape, one pixel, crop a coin, draw on it, resize without distorting, flip, rotate, move with the translation matrix, save | "argparse lets one script run on any photo", "(0, 0) is top-left: drawing takes (x, y), reading takes [y, x]", "A crop is a slice, rows first: image[y0:y1, x0:x1]", "Every drawing call takes points as (x, y) and colours as B, G, R", "cv2.flip's number names the axis the picture turns over", "A fixed (width, height) distorts the photo; keeping the aspect ratio does not", "Translation is a matrix: tx across, ty down", "imutils.rotate keeps the frame and loses the corners; rotate_bound grows it" |
| 2 | `task2_channels_masking.py` | `cv2.add` against NumPy's `+` past 255, a circular mask on one coin, a pixelated background, a logo watermark (no blur or threshold: those are chapter 4) | "Brightening is adding: cv2.add stops at 255, NumPy starts again at 0", "and, or, xor, not combine black-and-white pictures one pixel at a time", "A mask is a stencil: white keeps, black hides", "Pick the flag by the job: nearest, linear or area" |
| 3 | `task3_drawing_text.py` | a labelled scene with a centred title: `(x, y)` for drawing, `[y, x]` for reading back | "(0, 0) is top-left: drawing takes (x, y), reading takes [y, x]", "Every drawing call takes points as (x, y) and colours as B, G, R", "putText places the text's bottom-left corner, not its top-left", "Eight built-in fonts, three settings, and no Arabic" |
| 4 | `task4_quadrants.py` | four real quarters of the coins photo, and the swapped-axes mistake that still glues back together | "(0, 0) is top-left: drawing takes (x, y), reading takes [y, x]", "A crop is a slice, rows first: image[y0:y1, x0:x1]" |

## Chapter 4: Image processing

| | task | what you do | practises (deck *The picture draws its own mask*, `sessions_1_2.html`; deck *Edges, contours and the count*, `sessions_3_4.html`) |
|---|---|---|---|
| 1 | `task1_threshold_morphology.py` | Otsu on the coins, then a lamp on one side: one T loses the dark third, an adaptive threshold keeps it; clean 150 specks of dust with an opening and chart specks left against coin pixels lost | `sessions_1_2.html`: "You do not guess T: Otsu tries every T and keeps the best split", "One T cannot suit uneven light: Otsu joins the corner to the coins", "adaptiveThreshold gives every pixel its own T, from its own neighbourhood", "blockSize sets how local the comparison is; C sets how strict", "Opening removes the specks the threshold left; closing fills the holes" |
| 2 | `task2_edges_coins.py` | Sobel magnitude and orientation, Canny with fixed and automatic thresholds, contours: **24 coins**, every line yours; chart the count against the number of dilations | `sessions_3_4.html`: "Sobel is another kernel, but it subtracts: right minus left is gX", "gX and gY make the gradient, an arrow: length is magnitude, angle is direction", "Two thresholds decide which pixels are edges", "auto_canny sets both thresholds 33% either side of each image's median", "EXTERNAL keeps the 24 outer contours; TREE also finds the holes and the hierarchy", "Chapter 1's promise kept: 24 coins, every step named" |
| 3 | `task3_blur_noise.py` | five blurs against two noises, scored by PSNR: with the same 5 × 5 kernel the median beats the Gaussian on salt and pepper and loses on Gaussian noise | `sessions_1_2.html`: "A blur slides a kernel over the picture and replaces each pixel by the average", "GaussianBlur is a weighted average: close neighbours count more", "A Gaussian blur smears salt-and-pepper noise; the median removes it", "bilateralFilter gives weight only to near and similar pixels", "Four blurs, the same photo: pick by the noise you have" |
| 4 | `task4_document_scanner.py` | a tool for your own photo: the page's four corners, put in order, warped flat, made to look scanned. It is the first half of the Final Project's price-tag scanner (part A1) | `sessions_3_4.html`: "Two thresholds decide which pixels are edges", "A contour is the list of points around one white region", "Four corners flatten a tilted price tag: the final project's first step", "Three calls flatten any page: corners, the perspective matrix, the warp" |

## Chapter 5: CNNs (after the deep-learning deck)

| | task | what you do | practises (deck *Deep Computer Vision with CNNs*, `Chapter 5/slides/chapter_5.html`) |
|---|---|---|---|
| 1 | `task1_cnn_fashion_mnist.ipynb` | the chapter notebook's CNN on Fashion-MNIST: the last 5,000 training pictures for validation (never the test set), a learning curve, then the test set once: about 85 % after 3 epochs on 12,000 pictures, 2 minutes on a laptop CPU | "Conv2D asks for five choices; training fills in the weights", "MaxPooling2D needs one number: the block size", "Dropout cuts the overfitting gap from 12.8 to 7.5 points" |
| 2 | `task2_convolution_by_hand.ipynb` | a convolution loop in NumPy that matches `cv2.filter2D`, the output-size rule for padding and strides, Sobel by hand on the coins, and how much faster the library is | "One output is nine multiplies and one add", "Slide it, add a bias, apply ReLU: a feature map", "Conv2D asks for five choices; training fills in the weights", "Strides skip positions; padding adds a ring of zeros", "‘valid’ can skip the last inputs; ‘same’ reads them all" |
| 3 | `task3_pooling_and_parameters.ipynb` | max and average pooling by hand, the one-pixel shift, and a weight table that lands on the **1,413,834** Keras counts | "Cheap in weights, expensive in memory", "Max pooling keeps the largest of each 2 × 2 block", "Max keeps the peak; average keeps the mean", "MaxPooling2D needs one number: the block size", "Pooling absorbs a one-pixel shift, not a whole block" |
| 4 | `task4_transfer_learning_shirts.ipynb` | ResNet50 from ImageNet on the Final Project's shirt photos: a 60/20/20 split by photo, train the head, then fine-tune the last stage at a 100× lower rate with its batch norm kept frozen, and open the test set once: about 90 % on 47 test photos, where guessing gets 20 %; one minute on a CPU. Part A2 of the project builds on this | "No ‘capybara’ in ResNet18: keep its base, swap its head", "Transfer learning, counted: train 0.05% first, then fine-tune the rest" |

## Chapter 6: classification, detection, segmentation, serving

| | task | what you do | practises (deck *One Dataset, Three Tasks, One API*, `Chapter 6/slides/chapter_6.html`) |
|---|---|---|---|
| 1 | `task1_masks_boxes_counts.ipynb` | the 24 coins as one mask each: a flag, 24 boxes checked against `cv2.boundingRect`, a count; then two coins touch and the merged (semantic) mask counts one blob less | "One photo, three labels", "One set of masks gives the flag, the boxes and the count", "Counting blobs in a semantic mask gives 6 for 3 riders" |
| 2 | `task2_iou_nms.ipynb` | IoU and greedy non-max suppression by hand on `(x1, y1, x2, y2)` boxes: 71 raw boxes become one per coin; checked against `cv2.dnn.NMSBoxes`; a chart of boxes kept against the threshold | "A predicted box is a true positive when its IoU with the truth is at least 0.5", "Non-max suppression keeps the best box and deletes its duplicates", "AP is the area under precision-recall: rank the boxes, then mark each true positive" |
| 3 | `task3_metrics_baselines.ipynb` | accuracy, precision and recall (defined here: NLP chapter 4 teaches them later), count MAE, IoU and Dice, each next to its baseline on the chapter's PASCAL VOC labels | "Both classifiers beat the majority-class baseline by 19 to 20 points", "Precision: how many positive predictions are right? Recall: how many person photos are found?", "At a threshold of 0.5, YOLO26n counts better, but Faster R-CNN has the higher AP", "Dice is never lower than IoU: Dice = 2 IoU / (1 + IoU)", "Pixel accuracy misleads: an all-background baseline scores 93.6%, but IoU 0", "All three tasks beat their baseline by a clear margin" |
| 4 | `task4_fastapi_service.ipynb` | a FastAPI service with `/health`, `/classify`, `/count`, `/detect` and `/segment` (a base64 PNG mask), tested inside the notebook; `/count` on `coins.jpg` returns 24; the last cell starts the server for real | "An endpoint is an address: send a photo, get JSON back", "One request: the photo goes in, 3 boxes come back as JSON", "Four endpoints, one per question"; `Chapter 6/04_serving_fastapi.ipynb` |

Chapter 6's own notebooks run YOLO and DeepLabV3 on PASCAL VOC; these tasks work the same ideas with NumPy and
OpenCV, so they run on any laptop in seconds.

## Bonus: webcam scripts

`Computer Vision/Bonus/` holds four optional webcam scripts (live video, recording, Haar face detection). See its
`README.md`; do them after chapter 6's slide "Non-max suppression keeps the best box and deletes its duplicates".

## Requirements

- Chapters 1-2: Word, Google Docs or LibreOffice.
- Chapters 3-4: `pip install opencv-python numpy matplotlib`. No network.
- Chapter 5: also `tensorflow` and, for task 4, `scikit-learn` (CPU is enough; tasks 1 and 4 train for a few minutes). The first run downloads
  Fashion-MNIST (about 30 MB) and the ResNet50 ImageNet weights (about 95 MB), so it needs the network once.
- Chapter 6: task 3 reads `Chapter 6/index.json` (the chapter's labels; no images needed). Task 4 also needs
  `pip install fastapi uvicorn python-multipart httpx`.

The pictures come from the course folder: `Chapter 4/coins.jpg` and the other chapter 4 coin photos,
`Chapter 3/session 3/images/OpenCV_Logo.png`, `Chapter 4/practice/images/milstein-backing.jpeg`, and the shirt photos
of `Final Project/starter/data/shirts/` (CC0, Alexey Grigorev's clothing dataset; credits in `Final Project/starter/data/README.md`).

For whoever edits the tasks: the Word files are written by `python3 nbbuild/word_tasks.py`. For the Python files and notebooks the
worked answer is the source: write the student's part between `# >>> TODO n: what to do` and `# <<<`, then run
`python3 slides_kit/task_starters.py "Computer Vision/tasks"`.
