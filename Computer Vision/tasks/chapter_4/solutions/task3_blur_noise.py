# USAGE
# python3 solutions/task3_blur_noise.py
#
# Chapter 4, task 3 - Pick the blur for the noise (worked answer)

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
ap.add_argument("-i", "--image", default=None, help="path to a clean photo")
args = vars(ap.parse_args())

path = args["image"] or image_path("Chapter 4/session 1/images/car.png", "fruits.jpg")
clean = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if clean is None:
    raise SystemExit("could not read {}".format(path))
print("using", path)
rng = np.random.default_rng(0)

# ------------------- 1. Two kinds of noise -------------------
salt_pepper = clean.copy()
dice = rng.random(clean.shape)
salt_pepper[dice < 0.05] = 0
salt_pepper[dice > 0.95] = 255
gaussian = np.clip(clean.astype(np.float64) + rng.normal(0, 20, clean.shape), 0, 255).astype("uint8")

# ------------------- 2. Five filters -------------------
FILTERS = {
    "blur 5x5": lambda im: cv2.blur(im, (5, 5)),
    "GaussianBlur 5x5": lambda im: cv2.GaussianBlur(im, (5, 5), 0),
    "medianBlur 3": lambda im: cv2.medianBlur(im, 3),
    "medianBlur 5": lambda im: cv2.medianBlur(im, 5),
    "bilateral 9": lambda im: cv2.bilateralFilter(im, 9, 75, 75),
}

# ------------------- 3 and 4. Score them, and look -------------------
best = {}
for noise_name, noisy in (("salt and pepper", salt_pepper), ("gaussian", gaussian)):
    scores = {name: cv2.PSNR(clean, f(noisy)) for name, f in FILTERS.items()}
    print("\n{} noise -- PSNR against the clean photo, higher is better".format(noise_name))
    print("  {:<18} {:6.2f} dB".format("(no filter)", cv2.PSNR(clean, noisy)))
    for name, score in sorted(scores.items(), key=lambda kv: -kv[1]):
        print("  {:<18} {:6.2f} dB".format(name, score))
    winner, loser = max(scores, key=scores.get), min(scores, key=scores.get)
    best[noise_name] = winner
    cv2.imshow("{}: noisy | best, {} | worst, {}".format(noise_name, winner, loser),
               np.hstack([noisy, FILTERS[winner](noisy), FILTERS[loser](noisy)]))
cv2.waitKey(0)
cv2.destroyAllWindows()

assert best["salt and pepper"].startswith("median"), "a median should win on salt-and-pepper noise"

# Answer: salt and pepper is a few pixels that are completely wrong. An average
# smears each of them into its neighbours; the median simply ignores them,
# because a 0 or a 255 is never the middle value of its window. Gaussian noise
# is every pixel a little wrong, and there averaging -- which the Gaussian blur
# does, with sensible weights -- is exactly what cancels it.
