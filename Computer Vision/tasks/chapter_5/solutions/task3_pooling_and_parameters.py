# USAGE
# python3 solutions/task3_pooling_and_parameters.py
#
# Chapter 5, task 3 - Pooling, and counting the parameters by hand (worked answer)

import numpy as np


def pool2d(x, size=2, stride=2, op="max"):
    reduce = np.max if op == "max" else np.mean
    out_h = (x.shape[0] - size) // stride + 1
    out_w = (x.shape[1] - size) // stride + 1
    return np.array([[reduce(x[i * stride:i * stride + size, j * stride:j * stride + size])
                      for j in range(out_w)] for i in range(out_h)])


# ------------------- 1. Pooling -------------------
x = np.array([[1, 3, 2, 1],
              [4, 6, 5, 0],
              [7, 2, 9, 8],
              [1, 0, 3, 4]], dtype=float)
print("max pool:\n", pool2d(x))
print("average pool:\n", pool2d(x, op="avg"))
assert pool2d(x).tolist() == [[6, 5], [7, 9]]
assert pool2d(x, op="avg").tolist() == [[3.5, 2.0], [2.5, 6.0]]

# ------------------- 2. A one-pixel shift -------------------
glyph = np.zeros((8, 8))
glyph[1:7, 2:5] = 1
glyph[3, 3] = glyph[4, 3] = 0


def moved_right(a, n):
    out = np.zeros_like(a)
    out[:, n:] = a[:, :a.shape[1] - n]
    return out


pooled = [pool2d(g) for g in (glyph, moved_right(glyph, 1), moved_right(glyph, 2))]
print("\nmoved 1 px -> pooled output unchanged:", np.array_equal(pooled[0], pooled[1]))
print("moved 2 px -> pooled output moves one cell:", np.array_equal(pooled[2][:, 1:], pooled[0][:, :-1]))
assert np.array_equal(pooled[0], pooled[1])
assert np.array_equal(pooled[2][:, 1:], pooled[0][:, :-1])


# ------------------- 3. Count the parameters -------------------
def conv_params(kernel, channels_in, filters):
    return kernel * kernel * channels_in * filters + filters


def dense_params(inputs, units):
    return inputs * units + units


LAYERS = [("conv", 64, 7), ("pool",), ("conv", 128, 3), ("conv", 128, 3), ("pool",),
          ("conv", 256, 3), ("conv", 256, 3), ("pool",), ("flatten",),
          ("dense", 128), ("dropout",), ("dense", 64), ("dropout",), ("dense", 10)]

shape, total = (28, 28, 1), 0
print("\n{:<18} {:<16} {:>10}".format("layer", "output shape", "params"))
for layer in LAYERS:
    params = 0
    if layer[0] == "conv":
        _, filters, kernel = layer
        params = conv_params(kernel, shape[2], filters)
        shape = (shape[0], shape[1], filters)
        name = "Conv2D({}, {})".format(filters, kernel)
    elif layer[0] == "pool":
        shape = (shape[0] // 2, shape[1] // 2, shape[2])
        name = "MaxPooling2D(2)"
    elif layer[0] == "flatten":
        shape = (shape[0] * shape[1] * shape[2],)
        name = "Flatten"
    elif layer[0] == "dense":
        params = dense_params(shape[0], layer[1])
        shape = (layer[1],)
        name = "Dense({})".format(layer[1])
    else:
        name = "Dropout(0.5)"
    total += params
    print("{:<18} {:<16} {:>10,}".format(name, str(shape), params))
print("{:<35} {:>10,}".format("total", total))

assert total == 1413834, "the number model.summary() prints for this CNN"

# Answer: one 7x7 filter is 49 weights and a bias, and the same 50 numbers slide
# over every position of the picture. The Dense layer gives each of its 128
# units its own weight for every one of the 2,304 inputs.
