"""The three figures that show a CNN's third dimension: depth.

Everything on this deck before these was drawn one channel at a time, which is the
single most common misunderstanding about convolution: a 3 x 3 filter is not 9 numbers,
it is 9 x (input depth), and it reads every channel at once.

  conv_depth.gif   one output pixel, worked out across all three input channels,
                   asserted against three cv2.filter2D calls
  volumes.gif      the tensor as it travels through VGG16, drawn as volumes, with the
                   parameter total asserted against the published 138,357,544
  rf_image.gif     what one neuron sees on a real photograph, measured by propagating a
                   single pixel forward and asserted against the receptive-field formula

Imported by build.py; run this file directly to rebuild only these three.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C5 = os.path.dirname(HERE)
CV = os.path.dirname(C5)
sys.path.insert(0, os.path.join(CV, "slides_kit"))
sys.path.insert(0, C5)

import cv2
import numpy as np

import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN, MARK_SOFT, FLAG_SOFT
import solid as S

W = 960
CHANNEL_COLOUR = {"R": (198, 74, 60), "G": (76, 148, 92), "B": (58, 108, 184)}


def frame(title, say=None, h=470):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    if say:
        f.text(24, 56, say, 15.5, "serif", QUIET)
    return f


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


# --------------------------------------------------------------- isometric boxes
DX, DY = 0.46, 0.30            # how far one unit of depth moves right and up


def box(f, x, y, w, h, depth, face, top=None, side=None, outline=RULE, lw=1.0):
    """A slab seen from the front-left: front face, top face, right face."""
    dx, dy = depth * DX, depth * DY
    top = top or blend(face, WHITE, .35)
    side = side or blend(face, INK, .18)
    f.shape([(x, y), (x + dx, y - dy), (x + w + dx, y - dy), (x + w, y)], fill=top, outline=outline, w=lw)
    f.shape([(x + w, y), (x + w + dx, y - dy), (x + w + dx, y + h - dy), (x + w, y + h)],
            fill=side, outline=outline, w=lw)
    f.rect(x, y, x + w, y + h, fill=face, outline=outline, w=lw)
    return x + w + dx, y + h


# ============================================================ 1. depth in a convolution
def gif_conv_depth(out, img):
    """One output pixel of a 3 x 3 x 3 convolution, channel by channel."""
    K = 3
    patch_xy = (120, 96)                                   # where the window sits
    x0, y0 = patch_xy
    patch = img[y0:y0 + K, x0:x0 + K].astype(np.float32)   # BGR, so channel 0 is blue

    rng = np.random.default_rng(1)
    kernel = np.round(rng.normal(0, 0.6, (K, K, 3)), 1).astype(np.float32)
    bias = 4.0

    # the same arithmetic three ways: by hand, per channel, and through cv2
    per_channel = [float((patch[:, :, c] * kernel[:, :, c]).sum()) for c in range(3)]
    hand = sum(per_channel) + bias
    ref = 0.0
    for c in range(3):
        full = cv2.filter2D(img[:, :, c].astype(np.float32), -1, kernel[:, :, c],
                            borderType=cv2.BORDER_CONSTANT)
        ref += float(full[y0 + 1, x0 + 1])
    ref += bias
    assert abs(hand - ref) < 1e-3, "the hand sum and cv2.filter2D disagree: %.4f vs %.4f" % (hand, ref)
    relu = max(hand, 0.0)

    ORDER = [(2, "R"), (1, "G"), (0, "B")]                 # BGR array, RGB on the slide
    STEPS = ["the input is a volume", "one window, all three channels",
             "channel R", "channel G", "channel B", "add them, add the bias, ReLU"]

    frames = []
    for step in range(len(STEPS)):
        f = frame("A 3 x 3 filter is really 3 x 3 x 3",
                  "Every convolution reads all the channels under its window and adds the "
                  "results into one number.", 524)
        f.text(24, 96, "step %d of %d: %s" % (step + 1, len(STEPS), STEPS[step]), 15, "bold", MARK)

        # the input volume, three channel slabs seen from the side
        f.text(24, 128, "input volume", 13, "monob", INK)
        PLANE, OFF_X, OFF_Y = 104, 42, 30
        big = cv2.resize(img[y0 - 12:y0 + 15, x0 - 12:x0 + 15], (PLANE, PLANE),
                         interpolation=cv2.INTER_NEAREST)
        for i, (c, name) in enumerate(ORDER):               # back to front, so B sits on top
            bx, by = 44 + (2 - i) * OFF_X, 320 - (2 - i) * OFF_Y
            plane = np.dstack([big[:, :, c]] * 3)
            f.image(plane, bx, by - PLANE, PLANE, PLANE, nearest=True)
            f.text(bx - 9, by - PLANE + 12, name, 13, "monob", CHANNEL_COLOUR[name], anchor="rm")
            if step >= 1:                                   # the window, on every channel
                wx, wy = bx + PLANE * 12.0 / 27, by - PLANE + PLANE * 12.0 / 27
                f.rect(wx, wy, wx + PLANE * 3.0 / 27, wy + PLANE * 3.0 / 27, outline=FLAG, w=2.0)
        f.text(24, 336, "27 x 27 pixels, 3 channels deep", 12, "mono", QUIET)

        # the kernel: one 3 x 3 slice per channel
        f.text(300, 128, "the filter", 13, "monob", INK)
        for i, (c, name) in enumerate(ORDER):              # one slice per channel, stacked
            kx, ky = 322, 142 + i * 80
            on = step in (0, 1) or STEPS[step].endswith(name) or step == 5
            f.text(kx - 10, ky + 38, name, 13, "monob",
                   CHANNEL_COLOUR[name] if on else FAINT, anchor="rm")
            f.grid(kernel[:, :, c], kx, ky, 26,
                   colour_of=lambda r, cc, v, nm=name, o=on: blend(
                       WHITE, CHANNEL_COLOUR[nm], (min(abs(float(v)), 1.2) / 1.2) * (.55 if o else .12)),
                   text_of=lambda r, cc, v, o=on: ("%+.1f" % v, INK if o else FAINT), px=10)
        f.text(300, 392, "3 x 3 x 3 = %d weights, plus 1 bias" % kernel.size, 12, "mono", QUIET)

        # the per-channel arithmetic
        f.text(520, 130, "what each channel contributes", 13, "monob", INK)
        shown = 0
        for i, (c, name) in enumerate(ORDER):
            y = 160 + i * 34
            lit = step >= 2 + i
            col = CHANNEL_COLOUR[name] if lit else FAINT
            f.text(540, y, "%s:" % name, 14, "monob", col)
            if lit:
                shown += per_channel[c]
                f.text(580, y, "sum(patch x weights) = %+8.1f" % per_channel[c], 13.5, "mono", INK)
        if step >= 5:
            f.line(540, 268, 900, 268, RULE)
            f.text(540, 276, "total        %+8.1f" % sum(per_channel), 13.5, "mono", INK)
            f.text(540, 300, "+ bias       %+8.1f" % bias, 13.5, "mono", INK)
            f.text(540, 324, "= %+.1f, and ReLU %s: %.1f"
                   % (hand, "passes it through" if hand > 0 else "clips it to zero", relu),
                   14, "monob", MARK)
            f.text(540, 352, "one number, one position of one map", 12.5, "mono", QUIET)

        f.text(24, 428, "Nine weights per channel, twenty-seven in all, and they collapse three "
               "channels into one number.", 15.5, "serif", INK)
        f.text(24, 452, "So a layer's filters are as deep as its input, and the next layer's filters "
               "are as deep as this layer has filters.", 15.5, "serif", INK)
        f.text(24, 486, "checked against three cv2.filter2D calls: difference %.1e"
               % abs(hand - ref), 13, "monob", GREEN)
        frames.append(f)
    D.save_gif(frames, os.path.join(out, "conv_depth.gif"), ms=1600, hold_last=3200)
    return hand, relu


# =================================================================== 2. the volumes
# each conv entry is a whole block: n_conv 3x3 convolutions, so its weights are the block's
VGG16 = [("input", 224, 3, None),
         ("block 1, two 3x3 convs", 224, 64, 2), ("pool", 112, 64, None),
         ("block 2, two 3x3 convs", 112, 128, 2), ("pool", 56, 128, None),
         ("block 3, three 3x3 convs", 56, 256, 3), ("pool", 28, 256, None),
         ("block 4, three 3x3 convs", 28, 512, 3), ("pool", 14, 512, None),
         ("block 5, three 3x3 convs", 14, 512, 3), ("pool", 7, 512, None)]
FOOT = 420                                                   # the first caption line


def gif_volumes(out):
    """VGG16 as volumes: the picture shrinks, the depth grows, the weights move to the end."""
    params, prev_depth = [], 3
    for name, side, depth, n_conv in VGG16:
        if n_conv:
            p = 0
            d_in = prev_depth
            for _ in range(n_conv):
                p += (3 * 3 * d_in + 1) * depth
                d_in = depth
            params.append(p)
            prev_depth = depth
        else:
            params.append(0)
    dense = (7 * 7 * 512 + 1) * 4096 + (4096 + 1) * 4096 + (4096 + 1) * 1000
    total = sum(params) + dense
    assert total == 138_357_544, "VGG16 should come to 138,357,544 weights, not %s" % "{:,}".format(total)

    acts = [(side * side * depth) for _, side, depth, _ in VGG16]
    stages = [(n, s, d, p) for (n, s, d, _), p in zip(VGG16, params)]

    # the geometry once: one cuboid per stage, laid along x and centred on the origin
    boxes, x = [], 0.0
    for name, side, depth, p in stages:
        w = 0.5 + 2.4 * (side / 224.0) ** 0.5                # so 224 and 7 are both visible
        d = 0.25 + 1.9 * (depth / 512.0) ** 0.5
        boxes.append((x, w, d, depth))
        x += d + 0.5
    span = x
    solids_all = []
    for (bx, w, d, depth) in boxes:
        corners, faces = S.cuboid(bx - span / 2, -w / 2, -w / 2, d, w, w)
        solids_all.append((corners, faces, blend(WHITE, MARK, .16 + .55 * (depth / 512.0))))

    def draw_stack(f, n_on, yaw_deg, pitch_deg=20):
        return S.draw(f, solids_all[:n_on], yaw=math.radians(yaw_deg),
                      pitch=math.radians(pitch_deg), scale=34, ox=480, oy=240)

    def footer(f, i):
        name, side, depth, p = stages[i]
        f.text(24, FOOT, "%s: %d x %d x %d = %s numbers held for the backward pass, %s"
               % (name, side, side, depth, "{:,}".format(acts[i]),
                  "{:,} weights".format(p) if p else "no weights of its own"), 15.5, "serif", INK)
        f.text(24, FOOT + 26, "The picture goes 224 to 7 while the depth goes 3 to 512: %s numbers at the "
               "start, %s at the end."
               % ("{:,}".format(acts[0]), "{:,}".format(acts[-1])), 15.5, "serif", INK)
        f.text(24, FOOT + 52, "All the convolutions together hold %s weights. The three dense layers that "
               "follow hold %s - %.0f%% of the model."
               % ("{:,}".format(sum(params)), "{:,}".format(dense), 100 * dense / total),
               15.5, "serif", INK)
        f.text(24, FOOT + 84, "the sum is %s, which is VGG16's published parameter count"
               % "{:,}".format(total), 13, "monob", GREEN)

    frames = []
    for upto in range(1, len(stages) + 1):                   # first it is built, one block at a time
        f = frame("The tensor, drawn as a volume",
                  "224 x 224 x 3 goes in. Every block trades width and height for depth.", 540)
        f.text(24, 96, "the width and height of the picture, and one slice per filter",
               13, "mono", QUIET)
        flats = draw_stack(f, upto, 26)
        assert max(p[1] for fl in flats for p in fl) < FOOT - 6, "a block reaches the captions"
        cx, cy = S.centre_of(flats[-1])
        name, side, depth, p = stages[upto - 1]
        # measured from the block's own outline, so the big first block does not swallow them;
        # the newest block is always the rightmost, so its right side is free
        top = min(p[1] for p in flats[-1])
        right = max(p[0] for p in flats[-1])
        f.text(cx, top - 20, "%d deep" % depth, 11.5, "monob", MARK, anchor="ma")
        f.text(right + 10, cy, "%d x %d" % (side, side), 11.5, "mono", INK, anchor="lm")
        footer(f, upto - 1)
        frames.append(f)

    # then it rocks, which shows the depth without ever turning the row edge-on
    ORBIT, SWING = 16, 26.0
    for k in range(ORBIT):
        t = 2 * math.pi * k / ORBIT
        yaw = 30 + SWING * math.sin(t)
        pitch = 20 + 5 * math.cos(t)
        f = frame("The tensor, drawn as a volume",
                  "The same eleven blocks, turned: the square face is the picture, the length "
                  "is the depth.", 540)
        # the two end shapes go in this fixed line: a label pinned to a rocking block lands
        # on its neighbour at some angle
        f.text(24, 96, "rocking through %d degrees: %d x %d x %d at the front, %d x %d x %d at the back"
               % ((round(2 * SWING),) + (stages[0][1],) * 2 + (stages[0][2],)
                  + (stages[-1][1],) * 2 + (stages[-1][2],)), 13, "mono", QUIET)
        flats = draw_stack(f, len(stages), yaw, pitch)
        assert max(p[1] for fl in flats for p in fl) < FOOT - 6, "a block reaches the captions"
        footer(f, len(stages) - 1)
        frames.append(f)
    D.save_gif(frames, os.path.join(out, "volumes.gif"), ms=900, hold_last=3200)
    return total, sum(params), dense


# ============================================================ 3. the receptive field
def gif_receptive_image(out, img):
    """What one neuron sees, measured by pushing a single pixel through the same stack."""
    LAYERS = [("conv 3x3", 3, 1), ("conv 3x3", 3, 1), ("pool 2x2", 2, 2),
              ("conv 3x3", 3, 1), ("conv 3x3", 3, 1), ("pool 2x2", 2, 2), ("conv 3x3", 3, 1)]

    # the formula: r <- r + (k - 1) * jump, jump <- jump * stride
    r, jump, formula = 1, 1, []
    for name, k, s in LAYERS:
        r = r + (k - 1) * jump
        jump = jump * s
        formula.append(r)

    # the measurement: put one 1 in an empty picture and see how far it spreads
    def spread(mask, k, s):
        hit = cv2.dilate(mask, np.ones((k, k), np.uint8))       # a conv touches k x k around it
        return hit[::s, ::s] if s > 1 else hit

    SIZE = 257
    probe = np.zeros((SIZE, SIZE), np.uint8)
    probe[SIZE // 2, SIZE // 2] = 1
    measured, cur, scale = [], probe, 1
    for name, k, s in LAYERS:
        cur = spread(cur, k, s)
        scale *= s
        cols = np.where(cur.any(0))[0]
        measured.append(int((cols[-1] - cols[0] + 1) * scale))   # in input pixels
    assert measured == formula, "the measured receptive field and the formula disagree: %s vs %s" \
        % (measured, formula)

    base = cv2.resize(img, (420, 420), interpolation=cv2.INTER_AREA)
    cy = cx = 210
    frames = []
    for i, (name, k, s_) in enumerate(LAYERS):
        f = frame("What one neuron actually sees",
                  "One cell of one feature map, and the patch of the photograph that can "
                  "still change it.", 516)
        half = min(measured[i], 419) // 2
        y0, y1 = max(cy - half, 0), min(cy + half + 1, 420)
        x0, x1 = max(cx - half, 0), min(cx + half + 1, 420)

        SHOW = 244
        dark = (base * 0.34).astype(np.uint8)
        dark[y0:y1, x0:x1] = base[y0:y1, x0:x1]
        f.image(dark, 24, 120, SHOW, SHOW)
        scale = SHOW / 420.0
        f.rect(24 + x0 * scale, 120 + y0 * scale, 24 + x1 * scale, 120 + y1 * scale,
               outline=FLAG, w=2.0)
        f.text(24, 120 + SHOW + 12, "the whole picture, 420 x 420", 12, "mono", QUIET)

        patch = cv2.resize(base[y0:y1, x0:x1], (132, 132), interpolation=cv2.INTER_NEAREST)
        f.image(patch, 316, 120, 132, 132, nearest=True)
        f.rect(316, 120, 448, 252, outline=FLAG, w=2.0)
        f.text(316, 262, "what it sees, enlarged", 12, "mono", QUIET)
        f.text(316, 282, "%d x %d pixels" % (measured[i], measured[i]), 13, "monob", MARK)

        f.text(520, 126, "after", 12.5, "monob", INK)
        f.text(636, 126, "window", 12.5, "monob", INK)
        f.text(736, 126, "stride so far", 12.5, "monob", INK)
        f.text(866, 126, "it sees", 12.5, "monob", INK)
        j = 1
        for row, (nm, kk, ss) in enumerate(LAYERS):
            y = 152 + row * 28
            lit = row <= i
            col = INK if lit else FAINT
            f.text(520, y, nm, 13, "mono", col)
            f.text(636, y, "%d x %d" % (kk, kk), 13, "mono", col)
            f.text(736, y, "%d" % j, 13, "mono", col)
            f.text(866, y, "%d px" % measured[row], 13,
                   "monob" if row == i else "mono", MARK if row == i else col)
            j *= ss
        f.text(24, 400, "Seven layers in, one number at the top depends on a %d x %d patch of the "
               "original photograph." % (measured[-1], measured[-1]), 15.5, "serif", INK)
        f.text(24, 424, "Nothing outside the orange square can change it. Depth, not filter size, "
               "is how a network comes to", 15.5, "serif", INK)
        f.text(24, 448, "see a whole object: every pooling layer doubles the stride, and the patch "
               "grows with it.", 15.5, "serif", INK)
        f.text(24, 482, "measured by pushing one pixel through the same stack: it matches the "
               "formula at every layer", 13, "monob", GREEN)
        frames.append(f)
    D.save_gif(frames, os.path.join(out, "rf_image.gif"), ms=1300, hold_last=3200)
    return measured


PHOTO = os.path.join(CV, "Chapter 4", "session 1", "images", "nature.jpg")


# ===================================== 4. the same window, rendered in 3D by manim
MANIM = os.path.expanduser("~/anaconda3/envs/manim/bin/manim")


def manim_conv3d(out, img, n=7, k=3):
    """Write the numbers the manim scene draws, then render it if manim is installed.

    The arithmetic is done and checked here; manim only draws. The rendered mp4 is
    committed, so a machine without manim still builds the deck - it just cannot
    regenerate this one figure.
    """
    import json
    import subprocess

    x0, y0 = 118, 94
    patch = img[y0:y0 + n, x0:x0 + n].astype(np.float32)
    top = left = (n - k) // 2
    win = patch[top:top + k, left:left + k]
    rng = np.random.default_rng(1)
    kernel = np.round(rng.normal(0, 0.6, (k, k, 3)), 1).astype(np.float32)
    bias = 4.0
    per = [float((win[:, :, c] * kernel[:, :, c]).sum()) for c in range(3)]
    total = sum(per) + bias

    ref = 0.0
    for c in range(3):
        full = cv2.filter2D(img[:, :, c].astype(np.float32), -1, kernel[:, :, c],
                            borderType=cv2.BORDER_CONSTANT)
        ref += float(full[y0 + top + 1, x0 + left + 1])
    ref += bias
    assert abs(total - ref) < 1e-3, "the hand sum and cv2.filter2D disagree in the 3D scene"

    json.dump({"n": n, "k": k, "top": top, "left": left,
               "patch": [patch[:, :, c].tolist() for c in range(3)],
               "line_r": "R:  %+8.1f" % per[2], "line_g": "G:  %+8.1f" % per[1],
               "line_b": "B:  %+8.1f" % per[0],
               "line_sum": "sum + bias  =  %+.1f" % total,
               "line_relu": "ReLU  ->  %.1f" % max(total, 0.0)},
              open(os.path.join(HERE, "conv3d_data.json"), "w"), indent=1)

    if not os.path.exists(MANIM):
        print("manim not installed - conv3d.mp4 left as committed (data file refreshed)")
        return total
    media = os.path.join(HERE, "_manim")
    subprocess.run([MANIM, "-qm", "--disable_caching", "--media_dir", media,
                    "-o", "conv3d.mp4", os.path.join(HERE, "manim_conv3d.py"), "ConvDepth"],
                   check=True, capture_output=True)
    src = os.path.join(media, "videos", "manim_conv3d", "720p30", "conv3d.mp4")
    subprocess.run(["cp", src, os.path.join(out, "conv3d.mp4")], check=True)
    print("manim: rendered conv3d.mp4 (%.1f MB)" % (os.path.getsize(src) / 1e6))
    return total


def main(out, img=None):
    if img is None:
        img = cv2.imread(PHOTO)                     # BGR, like every other figure here
        assert img is not None, PHOTO
        img = cv2.resize(img, (420, 420), interpolation=cv2.INTER_AREA)
    hand, relu = gif_conv_depth(out, img)
    total, conv_p, dense_p = gif_volumes(out)
    rf = gif_receptive_image(out, img)
    print("depth figures: conv pixel %.1f -> ReLU %.1f | VGG16 %s weights (%s conv, %s dense) | "
          "receptive field %s" % (hand, relu, "{:,}".format(total), "{:,}".format(conv_p),
                                  "{:,}".format(dense_p), rf))


if __name__ == "__main__":
    OUT_DIR = os.path.join(HERE, "images")
    if "--manim" in sys.argv:                      # slow, and needs the manim environment
        photo = cv2.resize(cv2.imread(PHOTO), (420, 420), interpolation=cv2.INTER_AREA)
        manim_conv3d(OUT_DIR, photo)
    else:
        main(OUT_DIR)
