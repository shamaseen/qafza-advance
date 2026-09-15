# USAGE
# python3 task1_cnn_fashion_mnist.py
#
# Chapter 5, task 1 - A CNN on Fashion-MNIST (Chapter 5)
# Fill in the TODOs. The worked answer is in solutions/task1_cnn_fashion_mnist.py.
# Needs tensorflow: pip install tensorflow

import numpy as np
import tensorflow as tf
from tensorflow import keras

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
	"Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# ------------------- 1. Load and prepare -------------------
(X_train_full, y_train_full), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()
print("raw training shape:", X_train_full.shape)

# TODO: scale the pixels to [0, 1]
# TODO: add the channel axis so the shape becomes (n, 28, 28, 1)
# TODO: keep the last 5000 training images as a validation set

# ------------------- 2. Build the CNN -------------------
# TODO: Conv2D(64, 7) -> MaxPool2 -> 2x Conv2D(128, 3) -> MaxPool2
#       -> 2x Conv2D(256, 3) -> MaxPool2 -> Flatten
#       -> Dense(128) -> Dropout(0.5) -> Dense(64) -> Dropout(0.5)
#       -> Dense(10, softmax)
#       all convolutions with padding="same" and ReLU

# ------------------- 3. Count the parameters -------------------
# TODO: print model.summary()
# Question: how many parameters does the first conv layer have, and why is it
# so few next to the Dense layers?
# Answer:

# ------------------- 4. Train -------------------
# TODO: compile with sparse_categorical_crossentropy and the nadam optimiser
# TODO: fit for 3 epochs with the validation set, then evaluate on the test set

# ------------------- 5. Predict -------------------
# TODO: predict the first 10 test images and print predicted vs true names

# ------------------- 6. Bonus -------------------
# TODO: retrain with keras.layers.RandomFlip("horizontal") and
#       RandomRotation(0.05) in front of the model, and say whether it helped
#       at 3 epochs
