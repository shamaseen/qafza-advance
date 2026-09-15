# USAGE
# python3 solutions/task2_convolution_by_hand.py
#
# Chapter 5, task 2 - A convolution, by hand (worked answer)

import argparse
import os
import time
import urllib.request

import cv2
import numpy as np

# ------------------- where the picture comes from -------------------
# The course image is found by walking up from this file, so the script runs
# from any folder. If the course folder is not there at all -- one file copied
# to another laptop, or into Colab -- it downloads a stand-in from OpenCV's own
# sample data into ./images/ next to this script instead.
HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/"


def find_course_file(course_file):
    folder = HERE
    for _ in range(6):
        candidate = os.path.join(folder, course_file)
        if os.path.exists(candidate):
            return candidate
        folder = os.path.dirname(folder)
    return None


def image_path(course_file, fallback):
    found = find_course_file(course_file)
    if found:
        return found
    cache = os.path.join(HERE, "images", fallback)
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        print("course image not found -- downloading {} ...".format(fallback))
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(SAMPLES + fallback, cache)
                break
            except Exception as exc:
                if attempt == 2:
                    raise SystemExit("could not download {}: {}\n"
                                     "Point at any image yourself instead: --image path/to/photo.jpg".format(fallback, exc))
                time.sleep(3)
    return cache


ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", default=None, help="a photo to find edges in")
args = vars(ap.parse_args())


def conv2d(x, kernel, stride=1, padding="valid"):
    kh, kw = kernel.shape
    if padding == "same":
        x = np.pad(x, ((kh // 2, kh // 2), (kw // 2, kw // 2)))
    out_h = (x.shape[0] - kh) // stride + 1
    out_w = (x.shape[1] - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = x[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = (window * kernel).sum()
    return out


# ------------------- 2. Check it against OpenCV -------------------
rng = np.random.default_rng(1)
x = rng.integers(0, 256, (37, 41)).astype(np.float64)
k = rng.normal(size=(3, 3))
mine = conv2d(x, k, padding="same")
theirs = cv2.filter2D(x, -1, k, borderType=cv2.BORDER_CONSTANT)
print("padding='same' by hand vs cv2.filter2D: largest difference {:.1e}".format(np.abs(mine - theirs).max()))

# ------------------- 3. The output-size rule -------------------
print("\ninput 37 x 41, kernel 3 x 3")
for padding in ("valid", "same"):
    for stride in (1, 2):
        got = conv2d(x, k, stride, padding).shape
        if padding == "valid":
            rule = ((37 - 3) // stride + 1, (41 - 3) // stride + 1)
        else:
            rule = (-(-37 // stride), -(-41 // stride))
        print("  padding={:<6} strides={}  ->  {}   the rule says {}".format(padding, stride, got, rule))
        assert got == rule

# ------------------- 4. On a real photo -------------------
path = args["image"] or image_path("Chapter 4/coins.jpg", "smarties.png")
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise SystemExit("could not read {}".format(path))
print("\nusing", path)
small = cv2.resize(gray, (200, int(gray.shape[0] * 200 / gray.shape[1]))).astype(np.float64)
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
vertical_edges = np.abs(conv2d(small, sobel_x, padding="same"))
horizontal_edges = np.abs(conv2d(small, sobel_x.T, padding="same"))
to_uint8 = lambda a: (a / max(a.max(), 1) * 255).astype("uint8")
cv2.imshow("input | vertical edges | horizontal edges",
           np.hstack([small.astype("uint8"), to_uint8(vertical_edges), to_uint8(horizontal_edges)]))
cv2.waitKey(0)

# ------------------- 5. Why the library exists -------------------
start = time.perf_counter()
conv2d(small, sobel_x, padding="same")
loop_s = time.perf_counter() - start
start = time.perf_counter()
cv2.filter2D(small, -1, sobel_x, borderType=cv2.BORDER_CONSTANT)
cv_s = time.perf_counter() - start
print("your loop {:.3f} s, cv2.filter2D {:.5f} s -- roughly {:.0f} times faster".format(loop_s, cv_s, loop_s / max(cv_s, 1e-9)))
cv2.destroyAllWindows()

assert np.allclose(mine, theirs)

# Answer: no. Flipping only rearranges the nine numbers, and a layer that learns
# them would simply learn the flipped arrangement instead. That is why deep
# learning keeps the name "convolution" for what is really a correlation.
