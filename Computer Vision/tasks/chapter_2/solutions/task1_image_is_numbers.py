# USAGE
# python3 solutions/task1_image_is_numbers.py
#
# Chapter 2, task 1 - An image is a table of numbers (worked answer)

import os
import cv2
import numpy as np

H, W = 200, 300

# ------------------- 1. A black picture -------------------
black = np.zeros((H, W, 3), dtype="uint8")
print("black: shape={}, dtype={}, values {}..{}".format(black.shape, black.dtype, black.min(), black.max()))

# ------------------- 2. A gradient, left to right -------------------
row = np.linspace(0, 255, W).astype("uint8")
gradient = np.tile(row, (H, 1))
cv2.imshow("gradient", gradient)

# ------------------- 3. A checkerboard -------------------
y, x = np.indices((H, W))
checker = np.where(((y // 25) + (x // 25)) % 2 == 0, 255, 0).astype("uint8")
cv2.imshow("checkerboard", checker)
cv2.waitKey(0)

# ------------------- 4. Zoom in far enough -------------------
print("top-left 5x5 of the gradient:")
print(gradient[:5, :5])

# ------------------- 5. Does saving keep the numbers? -------------------
os.makedirs("output", exist_ok=True)
cv2.imwrite("output/checker.png", checker)
cv2.imwrite("output/checker.jpg", checker)
png = cv2.imread("output/checker.png", cv2.IMREAD_GRAYSCALE)
jpg = cv2.imread("output/checker.jpg", cv2.IMREAD_GRAYSCALE)
jpg_diff = int(np.abs(jpg.astype(int) - checker.astype(int)).max())
print("PNG  identical: {}".format(np.array_equal(png, checker)))
print("JPEG identical: {}  (largest difference {})".format(np.array_equal(jpg, checker), jpg_diff))
cv2.destroyAllWindows()

assert gradient[0, 0] == 0 and gradient[0, -1] == 255
assert np.array_equal(png, checker) and not np.array_equal(jpg, checker)

# Answer: PNG is lossless -- it stores every number exactly. JPEG is lossy: it
# throws away detail the eye barely notices to make the file small, and a hard
# black-and-white edge is exactly the detail it smears.
