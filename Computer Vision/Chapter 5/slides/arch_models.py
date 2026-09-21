"""Build LeNet-5 and AlexNet as real Keras models, check them, and draw them with visualkeras.

    CUDA_VISIBLE_DEVICES="" ~/anaconda3/envs/tf/bin/python arch_models.py

The diagrams are drawn from the model objects, so a block's size follows the layer's real
output shape (on a log scale, so 4,096 and 6 fit one picture) - it cannot drift from the
network the way a hand-drawn diagram can. Every
shape is asserted against the architecture as published, and every parameter total
against the formula, before anything is drawn.

Writes images/lenet_arch_raw.png, images/alexnet_arch_raw.png and arch_models.json;
build.py frames them for the deck without needing TensorFlow.
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import tensorflow as tf
import visualkeras
from PIL import ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
L = tf.keras.layers
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

# the deck's palette
CONV = ("#d6e5f7", "#2a78d6")
POOL = ("#fbe1d5", "#c8393f")
DENSE = ("#dcefe2", "#2f8f52")


def lenet():
    """LeNet-5 as in the table: valid convolutions, average pooling, tanh."""
    return tf.keras.Sequential([
        tf.keras.Input((32, 32, 1)),
        L.Conv2D(6, 5, activation="tanh", name="C1"),
        L.AveragePooling2D(2, name="S2"),
        L.Conv2D(16, 5, activation="tanh", name="C3"),
        L.AveragePooling2D(2, name="S4"),
        L.Conv2D(120, 5, activation="tanh", name="C5"),
        L.Flatten(name="flat"),
        L.Dense(84, activation="tanh", name="F6"),
        L.Dense(10, activation="softmax", name="Out"),
    ], name="LeNet5")


def alexnet():
    """AlexNet as Geron's table gives it - including S8, the pool before the dense layers."""
    return tf.keras.Sequential([
        tf.keras.Input((227, 227, 3)),
        L.Conv2D(96, 11, strides=4, activation="relu", name="C1"),
        L.MaxPooling2D(3, strides=2, name="S2"),
        L.Conv2D(256, 5, padding="same", activation="relu", name="C3"),
        L.MaxPooling2D(3, strides=2, name="S4"),
        L.Conv2D(384, 3, padding="same", activation="relu", name="C5"),
        L.Conv2D(384, 3, padding="same", activation="relu", name="C6"),
        L.Conv2D(256, 3, padding="same", activation="relu", name="C7"),
        L.MaxPooling2D(3, strides=2, name="S8"),
        L.Flatten(name="flat"),
        L.Dense(4096, activation="relu", name="F9"),
        L.Dense(4096, activation="relu", name="F10"),
        L.Dense(1000, activation="softmax", name="Out"),
    ], name="AlexNet")


# what each layer must output, from the published architectures
EXPECT = {
    "LeNet5": {"C1": (28, 28, 6), "S2": (14, 14, 6), "C3": (10, 10, 16), "S4": (5, 5, 16),
               "C5": (1, 1, 120), "F6": (84,), "Out": (10,)},
    "AlexNet": {"C1": (55, 55, 96), "S2": (27, 27, 96), "C3": (27, 27, 256), "S4": (13, 13, 256),
                "C5": (13, 13, 384), "C6": (13, 13, 384), "C7": (13, 13, 256),
                "S8": (6, 6, 256), "F9": (4096,), "F10": (4096,), "Out": (1000,)},
}
FORMULA = {
    "LeNet5": (5 * 5 * 1 + 1) * 6 + (5 * 5 * 6 + 1) * 16 + (5 * 5 * 16 + 1) * 120
              + (120 + 1) * 84 + (84 + 1) * 10,
    "AlexNet": (11 * 11 * 3 + 1) * 96 + (5 * 5 * 96 + 1) * 256 + (3 * 3 * 256 + 1) * 384
               + (3 * 3 * 384 + 1) * 384 + (3 * 3 * 384 + 1) * 256
               + (6 * 6 * 256 + 1) * 4096 + (4096 + 1) * 4096 + (4096 + 1) * 1000,
}


def label(layer):
    shape = tuple(layer.output.shape[1:])
    if layer.name == "flat":
        return None
    dims = "x".join(str(d) for d in shape)
    return "%s\n%s" % (layer.name, dims)


def draw(model, path, scale_xy, scale_z, max_z, spacing, max_xy=260):
    font = ImageFont.truetype(MONO, 18)

    def text(i, layer):
        # every label below its block, where the 3D faces and the funnel never reach, and
        # every other one a row lower, so neighbours never share a line
        t = label(layer) or ""
        return ((" \n \n" + t) if (t and i % 2) else t, False)    # " ", not "": visualkeras measures an empty line as 0 px tall

    # visualkeras still reads layer.output_shape, which Keras 3 removed; give it back
    for layer in model.layers:
        object.__setattr__(layer, "output_shape", tuple(layer.output.shape))

    colors = {L.Conv2D: {"fill": CONV[0], "outline": CONV[1]},
              L.MaxPooling2D: {"fill": POOL[0], "outline": POOL[1]},
              L.AveragePooling2D: {"fill": POOL[0], "outline": POOL[1]},
              L.Dense: {"fill": DENSE[0], "outline": DENSE[1]}}
    im = visualkeras.layered_view(model, legend=False,       # build.py draws a one-row legend
                                  font=font, font_color="#16242e",
                                  color_map=colors, type_ignore=[L.Flatten],
                                  background_fill="#f7f8f9", spacing=spacing, padding=44,
                                  scale_xy=scale_xy, scale_z=scale_z, max_z=max_z, max_xy=max_xy,
                                  one_dim_orientation="y",   # a flat vector stands upright
                                  # log10 of each dimension: 'accurate' clips AlexNet's 4,096 and
                                  # 1,000 to the same height, this keeps every block in order
                                  sizing_mode="logarithmic",
                                  text_callable=text, text_vspacing=6, draw_funnel=True)
    im.save(path)
    return im.size


report = {}
# LeNet gets wider gaps, or its legend wraps onto a second row
for build, scale_xy, scale_z, max_z, spacing in ((lenet, 5.0, 1.5, 110, 64), (alexnet, 3.4, 1.2, 70, 34)):
    m = build()
    for name, want in EXPECT[m.name].items():
        got = tuple(m.get_layer(name).output.shape[1:])
        assert got == want, "%s %s: the model gives %s, the architecture says %s" % (m.name, name, got, want)
    params = m.count_params()
    assert params == FORMULA[m.name], "%s: Keras counts %d, the formula %d" % (m.name, params, FORMULA[m.name])
    dense = sum(l.count_params() for l in m.layers if isinstance(l, L.Dense))
    size = draw(m, os.path.join(OUT, "%s_arch_raw.png" % m.name.lower()), scale_xy, scale_z, max_z, spacing)
    report[m.name] = {"params": params, "dense": dense, "size": size,
                      "layers": [(l.name, list(l.output.shape[1:]), l.count_params())
                                 for l in m.layers if l.name != "flat"]}
    print("%-8s %s parameters (Keras = formula), %.0f%% in the dense layers, drawn %s"
          % (m.name, "{:,}".format(params), 100 * dense / params, size))

report["palette"] = {"convolution": CONV, "pooling": POOL, "dense": DENSE}
json.dump(report, open(os.path.join(HERE, "arch_models.json"), "w"), indent=1)
