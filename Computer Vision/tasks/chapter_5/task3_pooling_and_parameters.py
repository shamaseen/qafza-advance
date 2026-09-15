# USAGE
# python3 task3_pooling_and_parameters.py
#
# Chapter 5, task 3 - Pooling, and counting the parameters by hand
# Write max and average pooling, watch max pooling shrug off a one-pixel shift,
# then count every weight in the chapter's CNN and land on the exact number
# model.summary() prints. NumPy only -- no TensorFlow needed.
# The worked answer is in solutions/task3_pooling_and_parameters.py.

import numpy as np

# ------------------- 1. Pooling -------------------
# TODO: pool2d(x, size=2, stride=2, op="max" or "avg")
x = np.array([[1, 3, 2, 1],
              [4, 6, 5, 0],
              [7, 2, 9, 8],
              [1, 0, 3, 4]], dtype=float)
# TODO: work out the max-pool and average-pool results on paper first,
#       then check your function gives the same

# ------------------- 2. A one-pixel shift -------------------
glyph = np.zeros((8, 8))
glyph[1:7, 2:5] = 1
glyph[3, 3] = glyph[4, 3] = 0
# TODO: move the glyph 1 px and 2 px to the right (fill the gap with zeros)
# TODO: max-pool all three. Which pooled output is identical to the original's?

# ------------------- 3. Count the parameters -------------------
# TODO: conv_params(kernel, channels_in, filters) = kernel * kernel * channels_in * filters + filters
# TODO: dense_params(inputs, units) = inputs * units + units
# TODO: walk the chapter's CNN on a 28x28x1 image, printing each layer's output
#       shape and parameters (padding="same" keeps height and width; each
#       MaxPooling2D(2) halves them, rounding down):
#   Conv2D(64, 7) -> MaxPool -> Conv2D(128, 3) x2 -> MaxPool -> Conv2D(256, 3) x2
#   -> MaxPool -> Flatten -> Dense(128) -> Dropout -> Dense(64) -> Dropout -> Dense(10)
# TODO: print the total

# Question: the first Conv2D has 3,200 parameters and the first Dense has
# 295,040. Why is the convolution so cheap?
# Answer:
