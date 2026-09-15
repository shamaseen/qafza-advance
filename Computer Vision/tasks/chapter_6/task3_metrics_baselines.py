# USAGE
# python3 task3_metrics_baselines.py
#
# Chapter 6, task 3 - Scoring the three tasks, and the do-nothing baseline
# A score means nothing until you know what a model that does NOTHING would
# get. Compute the metrics Chapter 6 reports, by hand, next to the lazy answer.
# The worked answer is in solutions/task3_metrics_baselines.py.

import numpy as np

rng = np.random.default_rng(0)

# ------------------- 1. Classification: is there a person? -------------------
truth = rng.random(1000) < 0.2            # one image in five has a person
model = truth.copy()
wrong = rng.random(1000) < 0.12           # a model that is wrong 12% of the time
model[wrong] = ~model[wrong]
# TODO: count TP, FP, FN, TN and print accuracy, precision and recall for the model
# TODO: the same for a "model" that always answers "no person". What is its
#       accuracy? And its recall?

# ------------------- 2. Counting people -------------------
true_counts = rng.poisson(1.2, 500)
predicted = np.clip(true_counts + rng.integers(-1, 2, 500), 0, None)
# TODO: mean absolute error (MAE) of the model
# TODO: MAE of always predicting 0, and of always predicting the rounded average

# ------------------- 3. Segmentation: IoU and Dice -------------------
yy, xx = np.mgrid[:200, :200]
target = (xx - 100) ** 2 + (yy - 100) ** 2 <= 60 ** 2
# TODO: iou(a, b) and dice(a, b) for boolean masks
# TODO: move a copy of the disc 0, 10, 30 and 60 px right and print both scores
# TODO: check that Dice == 2 * IoU / (1 + IoU) every time

# ------------------- 4. Detection: precision and recall at IoU 0.5 -------------------
GT = [(10, 10, 60, 120), (100, 20, 150, 130), (200, 15, 250, 125)]          # x1, y1, x2, y2
PREDS = [((12, 12, 62, 118), 0.9), ((105, 25, 150, 140), 0.8),
         ((300, 10, 350, 100), 0.7), ((95, 20, 148, 128), 0.6)]
# TODO: from the most confident prediction down, match each to the ground-truth
#       box it overlaps most; a TP if IoU >= 0.5 and that box is still unmatched,
#       otherwise an FP. Unmatched ground truth is FN. Print precision and recall.

# Question: the fourth prediction overlaps a person almost perfectly, yet it is
# a false positive. Why -- and which step from task 2 would have removed it?
# Answer:
