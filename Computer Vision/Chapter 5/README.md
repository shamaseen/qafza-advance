# Computer Vision, chapter 5: Deep Computer Vision with CNNs

**Where it sits.** Course order: CV 1-4 -> Deep learning (`deeplearning/`) -> **CV 5** -> CV 6 -> NLP 1-6 ->
GenAI 1-2 -> Final Project. From CV 4 it takes the kernel (a small window of numbers you chose by hand); from the
deep learning lesson it takes dense layers, ReLU, softmax, cross-entropy, dropout and training by gradient descent.
It hands CV 6 a trained network that can be re-headed for a new task (transfer learning).

## The deck

`slides/chapter_5.html`: 68 lesson slides and an appendix of 17. Press **n** for the speaker notes. Running photograph: the capybara of
CV 2-4; running model: the Fashion-MNIST CNN that notebook 02 trains.

| part | what it answers |
|---|---|
| 1. Why CNNs | a dense layer cannot afford a photograph; the three kinds of layer; one photo through ResNet18 |
| 2. Convolution | one stop by hand (multiply, add, bias, ReLU), colour channels, feature maps, strides and padding |
| 3. Pooling | max vs average, shrinking, small shifts absorbed, and why a segmenter must not be shift-invariant |
| 4. Build one, then meet the famous ones | the head, our CNN (1,413,834 weights), dropout, augmentation, LeNet to ResNet |
| 5. What a CNN is for | Grad-CAM and an occlusion test, transfer learning, segmentation, detection (the bridge to CV 6) |

## The notebooks

Three short notebooks, one per stretch of the deck, each starting from its data and opening with what it recalls from
the deep learning chapter and the notebook before it. Run them in order from this folder (*Kernel → Restart & Run
All*); every code part carries a `#` comment and shell commands start with `!`.

| notebook | deck | data | what it does | CPU time |
|---|---|---|---|---|
| `01_convolution_and_pooling.ipynb` | parts 1-3 | the capybara photograph of CV 2-4 | counts what a dense layer costs (10,001,000 against 3,200), one convolution stop by hand checked against `cv2.filter2D` and `Conv2D`, two feature maps, strides and padding, max and average pooling, a one-pixel shift, global average pooling | under a minute |
| `02_build_and_train_a_cnn.ipynb` | part 4 | Fashion-MNIST | the chapter's CNN (1,413,834 weights, checked layer by layer), 5 epochs, the test set once, the hardest classes, augmentation, a residual unit and ResNet-34; saves `results/cnn_fashion.json` (the slide "Our CNN on Fashion-MNIST: 1.41M weights, 89.0% test accuracy" reads it), `results/cnn_fashion.keras` and `results/fashion_scale.npz` (notebook 03 loads them) | about 7 minutes |
| `03_transfer_learning_and_gradcam.ipynb` | part 5 | our CNN from 02, the capybara, `tf_flowers` | Grad-CAM on our CNN, the capybara through ResNet50 with Grad-CAM and an occlusion test, transfer learning with Xception (2 + 2 epochs; the slide "Transfer learning, counted: train 0.05% first, then fine-tune the rest" reads the two validation scores from its outputs), the test set once, a box head (the bridge to CV 6) | about 15 minutes |

The runs are short, so the scores are modest. The notebooks are built by `~/qafza_renders/nbbuild/cv5.py`
(`python3 cv5.py 03` rewrites only notebook 03). The older single notebook,
`Deep Computer Vision Using Convolutional Neural Networks.ipynb`, was removed on 2026-12-19; git has its history.

## Practise

`Computer Vision/tasks/chapter_5/`: 1 the chapter's CNN on Fashion-MNIST, 2 a convolution by hand, 3 pooling and
parameter counts, 4 transfer learning.
