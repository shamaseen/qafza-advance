"""The notebook's letters and network, shared by tasks 4 to 7.

    from emnist import X_train, y_train, X_val, y_val, build

The first import downloads EMNIST (536 MB) unless the notebook has done it. The test letters are left out on purpose:
the notebook opens them once, at its end.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"      # hide TensorFlow's start-up messages
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"     # use the processor only

import matplotlib.pyplot as plt               # pictures
import tensorflow_datasets as tfds            # ready-made datasets
from tensorflow import keras                  # layers, models, training

N_VAL = 10_000                                # letters kept aside, never trained on
BEST_RATE = 0.1                               # the best dropout rate in the notebook's section 7

# the 47 classes in EMNIST's order
LABELS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")

# load, turn upright, scale 0-255 to 0-1, and split: the notebook's sections 1 and 2
_X, _y = tfds.as_numpy(tfds.load("emnist/balanced", split="train", batch_size=-1, as_supervised=True))
_X = _X[..., 0].transpose(0, 2, 1).astype("float32") / 255
X_val, y_val = _X[:N_VAL], _y[:N_VAL]
X_train, y_train = _X[N_VAL:], _y[N_VAL:]


def build(dropout=0.0, batch_norm=False):
    """The notebook's network, 784 -> 512 -> 256 -> 47, with the two fixes as options."""
    keras.utils.set_random_seed(0)                          # every network starts from the same random weights
    model = keras.Sequential([keras.layers.Input((28, 28)), keras.layers.Flatten()])
    for neurons in (512, 256):
        model.add(keras.layers.Dense(neurons, kernel_initializer="he_normal"))
        if batch_norm:
            model.add(keras.layers.BatchNormalization())    # keeps the numbers in a usable range
        model.add(keras.layers.Activation("relu"))
        model.add(keras.layers.Dropout(dropout))            # a rate of 0.0 switches nothing off
    model.add(keras.layers.Dense(47, activation="softmax"))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def show(pictures, names):
    """Draw pictures in one row, each with its name above it."""
    fig, axes = plt.subplots(1, len(pictures), figsize=(12, 1.9))
    for ax, picture, name in zip(axes, pictures, names):
        ax.imshow(picture, cmap="gray")
        ax.set_title(name, fontsize=13)
        ax.axis("off")
    plt.show()
