"""Count what transfer learning actually trains: the notebook's Xception + a 5-class head.

    CUDA_VISIBLE_DEVICES="" ~/anaconda3/envs/tf/bin/python transfer.py

The model is built exactly as the chapter notebook builds it (weights=None: the counts
do not depend on the weights, so nothing is downloaded). Writes transfer.json, which
build.py turns into the Graphviz diagram without needing TensorFlow.
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
N_CLASSES = 5                                   # tf_flowers, as in the notebook
LR = (0.2, 0.01)                                # the notebook's two SGD learning rates

base = tf.keras.applications.Xception(weights=None, include_top=False, input_shape=(224, 224, 3))
avg = tf.keras.layers.GlobalAveragePooling2D()(base.output)
out = tf.keras.layers.Dense(N_CLASSES, activation="softmax")(avg)
model = tf.keras.Model(base.input, out)


def trainable(m):
    return int(sum(np.prod(w.shape) for w in m.trainable_weights))


head = (base.output.shape[-1] + 1) * N_CLASSES
base.trainable = False
frozen = trainable(model)
assert frozen == head, (frozen, head)            # step 1 trains the head and nothing else
base.trainable = True
unfrozen = trainable(model)
total = model.count_params()
bn_stats = total - unfrozen                      # batch-norm means and variances: never trained
assert bn_stats == sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)

report = {"base": base.count_params(), "head": head, "total": total, "frozen": frozen,
          "unfrozen": unfrozen, "bn_stats": bn_stats, "features": int(base.output.shape[-1]),
          "classes": N_CLASSES, "lr": LR, "layers": len(base.layers),
          "base_out": list(base.output.shape[1:])}
json.dump(report, open(os.path.join(HERE, "transfer.json"), "w"), indent=1)
print(report)
