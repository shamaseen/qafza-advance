# Deep Learning

What a neuron is, how it learns, and then a real network trained properly on a real
dataset — measuring what dropout does and wiring up the callbacks that decide when
to stop.

## Three files

| | |
|---|---|
| **`slides.html`** | 29 slides — open in a browser, arrow keys to move. The animations play and one slide is a live neuron you can drag. Press `g` to see every slide at once for revision, `1`–`7` to jump to a part, `?` for the full key list, `p` to print one slide per page. |
| **`deeplearning.ipynb`** | the hands-on half: EMNIST loaded, trained, measured |
| **`images/`** | seventeen generated pictures plus one credited third-party diagram |

```bash
pip install tensorflow tensorflow-datasets matplotlib
jupyter notebook deeplearning.ipynb
```

## The slides cover the theory

1. **A neuron is three things** — weights, bias, and the activation that makes depth
   worth having, with a live one you can drag
2. **Tensors** — a tensor is an array with a shape; a `Dense` layer is `x @ W + b`
3. **Training is four steps** — guess, measure the error, nudge each weight, repeat
4. **The chain rule** — multiply the slopes along the path; that is backpropagation
5. **Where one neuron gives up** — XOR, and the hidden layer that fixes it
6. **Underfitting and overfitting** — the same data at three capacities, and why
   the train/validation *gap* is the diagnostic rather than either score
7. **Normalisation, dropout, transfer learning** — with every claim measured
   rather than asserted

## The notebook does it for real

On **EMNIST balanced**: 47 classes of handwritten digits and letters, 112,800
training images.

| | |
|---|---|
| 1 | Load EMNIST — including the trap that its images arrive rotated 90° and flipped |
| 2 | Prepare it: transpose, scale to 0–1, split, batch, prefetch with `tf.data` |
| 3 | A baseline with no regularisation, and **both** failures: overfitting, and the underfitting that looks calm because it has no gap |
| 4 | **Dropout swept from 0.0 to 0.6** and plotted against accuracy — measured, not guessed |
| 5 | **Callbacks** one at a time: `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`, `CSVLogger`, and a custom one |
| 6 | The full run with the best rate plus batch norm, evaluated once on test, with a confusion matrix |
| 7 | **Transfer learning vs fine-tuning with ResNet50** — ImageNet weights borrowed, the three input requirements it imposes, feature extraction then fine-tuning, and an honest look at when borrowing is the wrong call |

Then five tasks with worked solutions, including two traps worth meeting on purpose:
`restore_best_weights` defaults to `False`, and an `EarlyStopping` patience below
`ReduceLROnPlateau`'s means the learning rate can never drop.

Everything runs on Fashion-MNIST instead with a three-line change, if you would
rather not install `tensorflow-datasets`.

## images/

Every one is drawn from a **real training run**, not sketched by hand:

| | |
|---|---|
| `01_activations.png` | sigmoid, tanh and ReLU on one axis set |
| `02_gradient_descent.gif` | a marker rolling down a loss curve at three learning rates |
| `03_learning.gif` | a boundary starting backwards at 1% accuracy and swinging into place |
| `04_forward_backward.gif` | signal forward, error back, weights nudged |
| `05_loss_curve.gif` | training and validation loss drawing themselves |
| `06_overfitting.png` | the moment validation turns upward |
| `07_dropout.gif` | a different half of the units switched off every step |
| `08_normalisation.png` | the signal dying, saturating, or staying put across 8 layers |
| `10_xor.gif` | a line sweeping every angle, never separating XOR — then the two-unit band that does |
| `11_batchnorm.gif` | the activation distribution at each layer, plain vs batch normalised |
| `12_tensors.png` | scalar, vector, matrix, image, batch — the ranks drawn out |
| `13_flatten.png` | a 28×28 picture unrolled into 784 numbers, and what that loses |
| `14_params.png` | where 100,480 comes from: 784 in, 128 units, one bias each |
| `15_chainrule.gif` | one forward pass, then the three slopes multiplied back along it |
| `16_dropout_accuracy.png` | dropout rate against accuracy, averaged over five runs |
| `17_underfit_overfit.png` | the same data at three capacities: too simple, about right, too complex |
| `18_transfer_vs_finetune.png` | the two stages, with the learning rates and trainable counts |

Change a learning rate in `make_visuals.py`, rerun it, and the pictures change too —
it trains a real neuron and a real MLP in numpy, nothing is faked:

```bash
python3 make_visuals.py
```

### One image is not mine

`19_feature_extraction_vs_finetuning.png` is a third-party diagram, added on
request. The author credit is on the image itself and repeated on the slide:
**thuwarakesh.medium.com**. No licence is stated at the source, so treat it as
all-rights-reserved — fine for teaching a class, but ask before publishing the deck
outside the course. See `images/19_feature_extraction_vs_finetuning.CREDIT.txt`.

Everything else here is generated by `make_visuals.py` and carries no such
restriction.
