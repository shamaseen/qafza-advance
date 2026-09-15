# USAGE
# python3 task4_transfer_learning_resnet50.py
#
# Chapter 5, task 4 - Transfer learning with ResNet50
# Borrow a network trained on ImageNet, teach it CIFAR-10 by training only a
# new head, then fine-tune its last stage at a much lower learning rate.
# Needs tensorflow. The first run downloads CIFAR-10 (about 170 MB) and the
# ResNet50 weights (about 95 MB). On a CPU each epoch takes a few minutes.
# The worked answer is in solutions/task4_transfer_learning_resnet50.py.

import numpy as np
import tensorflow as tf
from tensorflow import keras

TRAIN, TEST, SIZE = 5000, 1000, 96
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

# ------------------- 1. Data -------------------
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
# TODO: keep the first TRAIN training images and TEST test images (flatten the labels with .ravel())
# TODO: a tf.data pipeline that resizes each image to SIZE x SIZE, applies
#       keras.applications.resnet50.preprocess_input, batches by 32 and prefetches

# ------------------- 2. Borrow the base, add a head -------------------
# TODO: keras.applications.ResNet50(weights="imagenet", include_top=False,
#       input_shape=(SIZE, SIZE, 3), pooling="avg"), and set base.trainable = False
# TODO: inputs -> base(inputs, training=False) -> Dense(10, softmax)
#       (training=False keeps its BatchNorm layers frozen, even after you unfreeze)

# ------------------- 3. Stage 1: only the head learns -------------------
# TODO: compile with Adam(1e-3), print the number of trainable parameters,
#       fit for 3 epochs and evaluate

# ------------------- 4. Stage 2: fine-tune the last stage -------------------
# TODO: make only the layers whose name starts with "conv5" trainable
# TODO: recompile with Adam(1e-5) -- a hundred times lower -- then fit 2 more epochs

# ------------------- 5. Compare -------------------
# TODO: print both test accuracies and a few predicted vs true class names

# Question: why train the head alone first, instead of unfreezing everything at once?
# Answer:
