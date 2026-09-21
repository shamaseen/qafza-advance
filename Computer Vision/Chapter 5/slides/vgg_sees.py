"""Run a real, trained VGG16 on the capybara photograph and keep what it sees.

    CUDA_VISIBLE_DEVICES="" ~/anaconda3/envs/tf/bin/python vgg_sees.py

Needs TensorFlow and the ImageNet weights already in ~/.keras/models. Writes
vgg_sees.npz, which the ordinary build draws from, so the deck itself does not need
TensorFlow - only this one extraction does.

Everything on the "how a CNN sees" slide comes out of this file: the 64 filters VGG16
learned in its first layer, the feature maps at the end of each of its five blocks, the
share of each block that ReLU switched off, and a parameter count checked against the
library's own.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")         # the GPU here is newer than this TF build

import cv2
import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(os.path.dirname(HERE))
PHOTO = os.path.join(CV, "Chapter 4", "session 1", "images", "nature.jpg")
WEIGHTS = os.path.expanduser("~/.keras/models/vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5")
STAGES = ["block1_conv2", "block2_conv2", "block3_conv3", "block4_conv3", "block5_conv3"]
KEEP = 8                                                  # the most active maps per block

model = tf.keras.applications.VGG16(include_top=False, weights=WEIGHTS, input_shape=(224, 224, 3))

# the conv weights, counted two ways: by the library and by the formula
lib_params = model.count_params()
hand, d_in = 0, 3
for block in [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)]:
    out, n = block
    for _ in range(n):
        hand += (3 * 3 * d_in + 1) * out
        d_in = out
assert lib_params == hand == 14_714_688, (lib_params, hand)

first = model.get_layer("block1_conv1")
k1, b1 = first.get_weights()                              # (3, 3, 3, 64), (64,)
assert first.count_params() == (3 * 3 * 3 + 1) * 64 == 1792

bgr = cv2.resize(cv2.imread(PHOTO), (224, 224), interpolation=cv2.INTER_AREA)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
x = tf.keras.applications.vgg16.preprocess_input(rgb[None].copy())

# pre- and post-ReLU for the first layer, the second checked against the layer itself
pre = tf.nn.conv2d(x, k1, strides=1, padding="SAME") + b1
post_lib = tf.keras.Model(model.input, first.output)(x)
post_hand = tf.nn.relu(pre)
gap = float(tf.reduce_max(tf.abs(post_lib - post_hand)))
assert gap < 1e-3, "our ReLU(conv + b) and Keras' block1_conv1 disagree by %g" % gap
pre = pre.numpy()[0]
show_ch = int(np.argmax([np.abs(pre[:, :, c]).mean() for c in range(pre.shape[-1])]))

probe = tf.keras.Model(model.input, [model.get_layer(n).output for n in STAGES])
acts = [a.numpy()[0] for a in probe(x)]

maps, shapes, zeros, picks = [], [], [], []
for name, a in zip(STAGES, acts):
    order = np.argsort(-a.mean(axis=(0, 1)))[:KEEP]
    chosen = []
    for c in order:
        m = a[:, :, c]
        m = m / (m.max() or 1.0)
        side = min(m.shape[0], 112)
        chosen.append(cv2.resize(m, (side, side), interpolation=cv2.INTER_AREA))
    size = max(c.shape[0] for c in chosen)
    maps.append(np.stack([cv2.resize(c, (size, size), interpolation=cv2.INTER_NEAREST)
                          for c in chosen]).astype(np.float16))
    shapes.append(a.shape)
    zeros.append(float((a <= 0).mean()))
    picks.append(order)

np.savez_compressed(
    os.path.join(HERE, "vgg_sees.npz"),
    photo=bgr, kernels=k1, bias=b1,
    pre=pre[:, :, show_ch], post=np.maximum(pre[:, :, show_ch], 0), show_ch=show_ch,
    shapes=np.array(shapes), zeros=np.array(zeros), stages=np.array(STAGES),
    lib_params=lib_params, first_params=first.count_params(), relu_gap=gap,
    **{"maps_%d" % i: m for i, m in enumerate(maps)})
print("vgg_sees.npz: %s conv weights (library = formula) | first layer %s | "
      "ReLU check %.1e | zeros per block %s"
      % ("{:,}".format(lib_params), "{:,}".format(first.count_params()), gap,
         ["%.0f%%" % (100 * z) for z in zeros]))
