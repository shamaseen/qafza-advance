"""How a CNN sees an image - drawn from a real VGG16 run, not from a diagram.

The arrays come from vgg_sees.py, which runs the trained network in TensorFlow and
checks itself against the library. This file only draws them, so the ordinary build
needs nothing beyond NumPy, OpenCV and Pillow.

  cnn_sees.gif   the photograph as a volume, the 64 filters VGG16 learned, ReLU at work,
                 then the most active feature maps at the end of each of the five blocks
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C5 = os.path.dirname(HERE)
CV = os.path.dirname(C5)
sys.path.insert(0, os.path.join(CV, "slides_kit"))

import cv2
import numpy as np

import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN

W = 960
CH = {"R": (198, 74, 60), "G": (76, 148, 92), "B": (58, 108, 184)}
# what each block's maps show on this photograph - only what is visible in the render
SAYS = ["Block 1 keeps the whole picture: each map answers to one colour or one edge "
        "direction, everywhere at once.",
        "Block 2 has half the resolution, and its maps respond to combinations of block 1's "
        "edges rather than to single edges.",
        "Block 3 responds to texture - here mostly the leaves, which fill most of the "
        "photograph.",
        "Block 4 is patchy: most of each map is zero, and a few regions respond hard.",
        "Block 5 is 14 x 14, and only a few cells of each map fire at all."]


def vgg16_receptive_fields():
    """The receptive field at the end of each block, from VGG16's real layer sequence."""
    r, jump, out = 1, 1, []
    for n_conv in (2, 2, 3, 3, 3):
        r += n_conv * 2 * jump                         # each 3 x 3 conv adds 2 * jump
        out.append(r)                                  # the block's last conv, before its pool
        r += jump                                      # the 2 x 2 pool
        jump *= 2
    return out


def frame(title, say=None, h=540):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    if say:
        f.text(24, 56, say, 15.5, "serif", QUIET)
    return f


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def ramp(m):
    """One hue, white to blue: magnitude, never a rainbow."""
    m = np.clip(np.asarray(m, np.float32), 0, 1)[..., None]
    lo = np.array(WHITE[::-1], np.float32)            # BGR
    hi = np.array(blend(WHITE, MARK, .95)[::-1], np.float32)
    dark = np.array(INK[::-1], np.float32)
    out = np.where(m < .6, lo + (hi - lo) * (m / .6), hi + (dark - hi) * ((m - .6) / .4))
    return out.astype(np.uint8)


def diverging(m):
    """Orange for negative, white at zero, blue for positive."""
    m = np.asarray(m, np.float32)
    s = np.abs(m).max() or 1.0
    t = np.clip(m / s, -1, 1)[..., None]
    neg = np.array(blend(WHITE, FLAG, .95)[::-1], np.float32)
    pos = np.array(blend(WHITE, MARK, .95)[::-1], np.float32)
    white = np.array(WHITE[::-1], np.float32)
    out = np.where(t < 0, white + (neg - white) * (-t), white + (pos - white) * t)
    return out.astype(np.uint8)


def deck_of(f, tiles, x, y, size, dx, dy, border=RULE):
    """A stack of maps, back to front, so the depth is visible."""
    for i in range(len(tiles) - 1, -1, -1):
        tx, ty = x + i * dx, y - i * dy
        f.image(tiles[i], tx, ty, size, size, nearest=True)
        f.rect(tx, ty, tx + size, ty + size, outline=border, w=1.0)


def gif_cnn_sees(out, npz=None):
    npz = npz or os.path.join(HERE, "vgg_sees.npz")
    z = np.load(npz, allow_pickle=False)
    photo = z["photo"]
    kernels = z["kernels"]                             # (3, 3, 3, 64), RGB input order
    shapes = z["shapes"]
    zeros = z["zeros"]
    stages = [str(s) for s in z["stages"]]
    lib_params, first_params = int(z["lib_params"]), int(z["first_params"])
    assert lib_params == 14_714_688 and first_params == 1792
    frames = []

    # ---- 1. an image is a volume
    f = frame("How a CNN sees an image",
              "Step 1: to the network a photograph is not a picture. It is a block of numbers "
              "three deep.")
    f.image(photo, 24, 110, 250, 250)
    f.text(24, 370, "what you see", 13, "mono", QUIET)
    planes = [np.dstack([photo[:, :, c]] * 3) for c in (2, 1, 0)]
    deck_of(f, planes, 340, 180, 190, 46, 32)
    for i, name in enumerate(("R", "G", "B")):
        f.text(330 + i * 46, 180 - i * 32 + 12, name, 14, "monob", CH[name], anchor="rm")
    f.text(340, 392, "what it gets: 224 x 224 x 3", 13, "monob", INK)
    f.text(640, 150, "224 x 224 x 3 = %s numbers" % "{:,}".format(224 * 224 * 3), 14, "mono", INK)
    f.text(640, 178, "each between 0 and 255", 14, "mono", QUIET)
    f.text(640, 222, "height and width are where,", 14.5, "serif", INK)
    f.text(640, 246, "depth is which colour.", 14.5, "serif", INK)
    f.text(24, 452, "Every later layer is a block like this one - wider in depth, smaller in "
           "height and width - and each slice of depth", 15.5, "serif", INK)
    f.text(24, 476, "is called a feature map.", 15.5, "serif", INK)
    frames.append(f)

    # ---- 2. the 64 filters VGG16 actually learned
    f = frame("How a CNN sees an image",
              "Step 2: the first layer's 64 filters, exactly as VGG16 learned them from 1.2 "
              "million photographs.")
    for i in range(64):
        k = kernels[:, :, :, i]
        k = (k - k.min()) / ((k.max() - k.min()) or 1.0)
        sw = cv2.resize((k[:, :, ::-1] * 255).astype(np.uint8), (46, 46),
                        interpolation=cv2.INTER_NEAREST)
        x, y = 24 + (i % 16) * 54, 110 + (i // 16) * 56
        f.image(sw, x, y, 46, 46, nearest=True)
    f.text(24, 346, "each square is one filter: 3 x 3 pixels, 3 colours deep", 13, "mono", QUIET)
    f.text(24, 386, "Some are colour detectors, some are edges at an angle, some are a colour on "
           "one side of an edge. Nobody drew them:", 15.5, "serif", INK)
    f.text(24, 410, "they are what gradient descent found useful, and every trained CNN finds "
           "roughly the same ones in its first layer.", 15.5, "serif", INK)
    f.text(24, 444, "each filter: 3 x 3 x 3 = 27 weights + 1 bias, so 64 of them = %s - "
           "the library's own count" % "{:,}".format(first_params), 14, "mono", INK)
    f.text(24, 480, "the whole convolutional part of VGG16: %s weights, counted by Keras and "
           "by the formula - they agree" % "{:,}".format(lib_params), 13, "monob", GREEN)
    frames.append(f)

    # ---- 3. ReLU
    pre, post = z["pre"], z["post"]
    zero_share = float((post <= 0).mean())
    f = frame("How a CNN sees an image",
              "Step 3: every filter's answer goes through ReLU, which keeps the positives and "
              "turns the negatives to zero.")
    f.image(diverging(pre), 24, 120, 250, 250, nearest=True)
    f.text(24, 380, "filter %d, before ReLU" % int(z["show_ch"]), 13, "monob", INK)
    f.text(24, 398, "orange negative, blue positive", 12, "mono", QUIET)
    f.image(diverging(post), 330, 120, 250, 250, nearest=True)
    f.text(330, 380, "after ReLU: max(x, 0)", 13, "monob", INK)
    f.text(330, 398, "%.0f%% of it is now exactly zero" % (100 * zero_share), 12, "mono", MARK)
    f.text(640, 150, "the share of zeros after ReLU,", 14, "serif", INK)
    f.text(640, 172, "at the end of each block:", 14, "serif", INK)
    for i, zz in enumerate(zeros):
        y = 204 + i * 32
        f.text(640, y, "block %d" % (i + 1), 13, "mono", INK)
        f.rect(720, y, 720 + 190 * zz, y + 18, fill=blend(WHITE, MARK, .35 + .5 * zz))
        f.text(720 + 190 * zz + 8, y, "%.0f%%" % (100 * zz), 13, "monob", INK)
    f.text(24, 452, "The deeper the layer, the more of it is switched off: %.0f%% at block 1, "
           "%.0f%% at block 5. Deep units answer only" % (100 * zeros[0], 100 * zeros[-1]),
           15.5, "serif", INK)
    f.text(24, 476, "when their pattern is really there - which is what makes them useful.",
           15.5, "serif", INK)
    f.text(24, 506, "our max(conv + bias, 0) checked against Keras' own block1_conv1: "
           "difference %.1e" % float(z["relu_gap"]), 13, "monob", GREEN)
    frames.append(f)

    # ---- 4-8. what each block sees
    rfs = vgg16_receptive_fields()
    # measured independently: push one pixel through VGG16's real layer sequence and see
    # how far it spreads - the same method rf_image.gif uses
    probe, scale, measured = np.zeros((449, 449), np.uint8), 1, []
    probe[224, 224] = 1
    for n_conv in (2, 2, 3, 3, 3):
        for _ in range(n_conv):
            probe = cv2.dilate(probe, np.ones((3, 3), np.uint8))
        cols = np.where(probe.any(0))[0]
        measured.append(int((cols[-1] - cols[0] + 1) * scale))
        probe = cv2.dilate(probe, np.ones((2, 2), np.uint8))[::2, ::2]
        scale *= 2
    # a pixel grid can only resolve the field to the stride at that depth (1, 2, 4, 8, 16),
    # so the two agree to within one stride; the formula is the exact value we print
    strides = [1, 2, 4, 8, 16]
    assert all(abs(m - r) < j for m, r, j in zip(measured, rfs, strides)), \
        "formula %s, measured %s" % (rfs, measured)
    for b in range(5):
        maps = z["maps_%d" % b].astype(np.float32)
        h, w_, c = shapes[b]
        f = frame("How a CNN sees an image",
                  "Step %d: the %d most active of %d feature maps at the end of block %d, from "
                  "the photograph on the left." % (4 + b, len(maps), c, b + 1))
        f.image(photo, 24, 120, 170, 170)
        f.text(24, 300, "the input", 12, "mono", QUIET)
        tiles = [ramp(m) for m in maps]
        deck_of(f, tiles[:6], 240, 190, 170, 30, 18)
        for i, t in enumerate(tiles[:4]):
            f.image(t, 640 + (i % 2) * 150, 110 + (i // 2) * 150, 140, 140, nearest=True)
            f.rect(640 + (i % 2) * 150, 110 + (i // 2) * 150,
                   780 + (i % 2) * 150, 250 + (i // 2) * 150, outline=RULE)
        f.text(240, 392, "%d x %d x %d" % (h, w_, c), 15, "monob", MARK)
        f.text(240, 414, "%s" % stages[b], 12, "mono", QUIET)
        f.text(640, 418, "four of them, enlarged", 12, "mono", QUIET)
        f.text(24, 452, SAYS[b], 15.5, "serif", INK)
        f.text(24, 476, "Each cell here sees a %d x %d patch of the photograph, and %.0f%% of the "
               "block is zero after ReLU."
               % (min(rfs[b], 224), min(rfs[b], 224), 100 * zeros[b]), 15.5, "serif", QUIET)
        f.text(640, 438, "each cell sees %d x %d px" % (min(rfs[b], 224), min(rfs[b], 224)),
               13, "monob", MARK)
        frames.append(f)

    D.save_gif(frames, os.path.join(out, "cnn_sees.gif"), ms=3200, hold_last=4200)
    return zeros


def main(out):
    zeros = gif_cnn_sees(out)
    print("cnn_sees: zeros after ReLU per block %s" % ["%.0f%%" % (100 * v) for v in zeros])


if __name__ == "__main__":
    main(os.path.join(HERE, "images"))
