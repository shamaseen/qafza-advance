# USAGE
# python3 solutions/task3_metrics_baselines.py
#
# Chapter 6, task 3 - Scoring the three tasks, and the do-nothing baseline (worked answer)

import numpy as np

rng = np.random.default_rng(0)

# ------------------- 1. Classification: is there a person? -------------------
truth = rng.random(1000) < 0.2
model = truth.copy()
wrong = rng.random(1000) < 0.12
model[wrong] = ~model[wrong]
always_no = np.zeros(1000, dtype=bool)


def report(name, pred):
    tp, fp = int((pred & truth).sum()), int((pred & ~truth).sum())
    fn, tn = int((~pred & truth).sum()), int((~pred & ~truth).sum())
    accuracy = (tp + tn) / truth.size
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    print("  {:<20} accuracy {:5.1%}  precision {:5.1%}  recall {:5.1%}   TP {} FP {} FN {} TN {}"
          .format(name, accuracy, precision, recall, tp, fp, fn, tn))
    return accuracy, recall


print("CLASSIFICATION -- {} of 1000 images have a person".format(int(truth.sum())))
report("the model", model)
lazy_accuracy, lazy_recall = report("always 'no person'", always_no)

# ------------------- 2. Counting people -------------------
true_counts = rng.poisson(1.2, 500)
predicted = np.clip(true_counts + rng.integers(-1, 2, 500), 0, None)
mae = lambda p: float(np.abs(p - true_counts).mean())
model_mae = mae(predicted)
zero_mae = mae(np.zeros_like(true_counts))
average_mae = mae(np.full_like(true_counts, round(true_counts.mean())))
print("\nCOUNTING -- {:.2f} people per image on average".format(true_counts.mean()))
print("  the model            MAE {:.2f}".format(model_mae))
print("  always 0             MAE {:.2f}".format(zero_mae))
print("  always the average   MAE {:.2f}".format(average_mae))

# ------------------- 3. Segmentation: IoU and Dice -------------------
def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 1.0


def dice(a, b):
    total = a.sum() + b.sum()
    return 2 * (a & b).sum() / total if total else 1.0


yy, xx = np.mgrid[:200, :200]
target = (xx - 100) ** 2 + (yy - 100) ** 2 <= 60 ** 2
print("\nSEGMENTATION -- a disc of radius 60")
for shift in (0, 10, 30, 60):
    pred = (xx - 100 - shift) ** 2 + (yy - 100) ** 2 <= 60 ** 2
    i, d = iou(target, pred), dice(target, pred)
    print("  moved {:2d} px   IoU {:.3f}   Dice {:.3f}   2*IoU/(1+IoU) {:.3f}".format(shift, i, d, 2 * i / (1 + i)))
    assert abs(d - 2 * i / (1 + i)) < 1e-9
nothing = np.zeros_like(target)
print("  predict nothing  IoU {:.3f}   Dice {:.3f}".format(iou(target, nothing), dice(target, nothing)))

# ------------------- 4. Detection: precision and recall at IoU 0.5 -------------------
GT = [(10, 10, 60, 120), (100, 20, 150, 130), (200, 15, 250, 125)]
PREDS = [((12, 12, 62, 118), 0.9), ((105, 25, 150, 140), 0.8),
         ((300, 10, 350, 100), 0.7), ((95, 20, 148, 128), 0.6)]


def box_iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


matched, tp, fp = set(), 0, 0
for box, score in sorted(PREDS, key=lambda p: -p[1]):
    best = max(range(len(GT)), key=lambda g: box_iou(box, GT[g]))
    if box_iou(box, GT[best]) >= 0.5 and best not in matched:
        matched.add(best)
        tp += 1
    else:
        fp += 1
fn = len(GT) - len(matched)
print("\nDETECTION at IoU >= 0.5 -- TP {}  FP {}  FN {}   precision {:.2f}   recall {:.2f}"
      .format(tp, fp, fn, tp / (tp + fp), tp / (tp + fn)))

assert lazy_recall == 0.0 and lazy_accuracy > 0.75
assert model_mae < zero_mae and model_mae < average_mae
assert (tp, fp, fn) == (2, 2, 1)

# Answer: every person may be claimed by only one box. The fourth prediction
# lands on someone the second prediction already matched, so it is a duplicate --
# a false positive. Non-max suppression (task 2) would have deleted it first.
