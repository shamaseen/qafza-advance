# USAGE
# python3 task1_image_is_numbers.py
#
# Chapter 2, task 1 - An image is a table of numbers
# No photo this time. Build pictures out of nothing but NumPy, and prove to
# yourself that a picture IS its numbers.
# The worked answer is in solutions/task1_image_is_numbers.py.

import os
import cv2
import numpy as np

H, W = 200, 300

# ------------------- 1. A black picture -------------------
# TODO: np.zeros((H, W, 3), dtype="uint8") -- rows first, then columns, then channels
# TODO: print its shape, its dtype, and the smallest and largest value in it

# ------------------- 2. A gradient, left to right -------------------
# TODO: a grayscale (H, W) picture that runs from 0 on the left to 255 on the right
#       hint: np.linspace(0, 255, W) gives one row; np.tile repeats it H times

# ------------------- 3. A checkerboard -------------------
# TODO: 25 px squares, white where ((y // 25) + (x // 25)) is even
#       hint: y, x = np.indices((H, W))

# ------------------- 4. Zoom in far enough -------------------
# TODO: print the top-left 5x5 numbers of the gradient -- that is all a picture is

# ------------------- 5. Does saving keep the numbers? -------------------
# TODO: save the checkerboard as PNG and as JPEG into an "output" folder,
#       read both back, and compare each to the original with np.array_equal
# TODO: for the JPEG, print the largest difference

cv2.destroyAllWindows()

# Question: why does the PNG come back identical and the JPEG does not?
# Answer:
