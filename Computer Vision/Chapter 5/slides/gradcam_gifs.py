"""Where a classifier looks, and whether to believe the picture - drawn from gradcam.npz.

gradcam.py runs a real ResNet18 and an occlusion test in the torch environment; this
file only draws the result, so the build needs no framework.

  gradcam.gif   the model's five guesses for a photograph of a class it has never seen,
                the Grad-CAM map behind two of them, and the test that tells a map that
                points at evidence from a map that does not
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C5 = os.path.dirname(HERE)
CV = os.path.dirname(C5)
sys.path.insert(0, os.path.join(CV, "slides_kit"))

import numpy as np

import draw as D
from draw import Frame, INK, QUIET, RULE, FAINT, FIELD, WHITE, MARK, FLAG, GREEN

W = 960


def frame(title, say=None, h=540):
    f = Frame(W, h)
    f.text(24, 22, title, 22, "bold")
    if say:
        f.text(24, 56, say, 15.5, "serif", QUIET)
    return f


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def overlay(photo, cam, side=600):
    """One hue over a dimmed photo, only where the map is above a third of its peak, and the
    outline of the hottest 20% - the exact region the occlusion test blurs."""
    import cv2
    photo = cv2.resize(photo, (side, side), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    cam = cv2.resize(np.clip(cam, 0, 1), (side, side), interpolation=cv2.INTER_LINEAR)
    dim = photo * 0.6 + 255 * 0.4 * 0.3
    hue = np.array(FLAG[::-1], np.float32)
    a = np.clip((cam - 0.33) / 0.67, 0, 1)[..., None] ** 0.8 * 0.8
    out = (dim * (1 - a) + hue * a).astype(np.uint8)
    hot = (cam >= np.quantile(cam, 0.80)).astype(np.uint8)
    edges, _ = cv2.findContours(hot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, edges, -1, INK[::-1], 3, cv2.LINE_AA)
    return out


def gif_gradcam(out, npz=None):
    z = np.load(npz or os.path.join(HERE, "gradcam.npz"), allow_pickle=False)
    photo, names, top_p = z["photo"], [str(n) for n in z["names"]], z["top_p"]
    checks = z["checks"]                       # per class: base, hot-blurred, random-blurred, sd
    cams = [z["cam_first"], z["cam_second"]]
    frames = []

    # how the hottest 20% of each map breaks into blobs - the captions quote this
    import cv2
    blobs = []
    for cam in cams:
        n, _, st, _ = cv2.connectedComponentsWithStats((cam >= np.quantile(cam, .8)).astype(np.uint8))
        a = np.sort(st[1:, 4])[::-1]
        blobs.append((n - 1, a[0] / a.sum()))
    assert blobs[0][0] >= 2 and blobs[0][1] > .5, blobs    # the heron caption's "most of it, plus"

    # ---- 1. what it says
    f = frame("Where does a CNN look?",
              "A ResNet18 trained on ImageNet, shown a capybara - which is not one of its "
              "1,000 classes.")
    f.image(photo, 24, 104, 300, 300)
    f.text(372, 110, "its five best guesses", 14, "monob", INK)
    for i, (name, p) in enumerate(zip(names, top_p)):
        y = 144 + i * 44
        f.text(372, y, name, 15, "serif", INK)
        f.rect(600, y, 600 + 560 * p, y + 20, fill=blend(WHITE, MARK, .35 + .5 * (i == 0)))
        f.text(600 + 560 * p + 10, y + 1, "%.2f" % p, 13.5, "monob", INK)
    f.text(24, 446, "Its first guess is a bird - the heron standing in the water - and its "
           "second, for the animal, is a hippopotamus.", 15.5, "serif", INK)
    f.text(24, 470, "Sensible guesses from a model that has only ever seen those 1,000 "
           "classes. Now ask where it was looking.", 15.5, "serif", QUIET)
    frames.append(f)

    # ---- 2 and 3. the two maps
    for k in range(2):
        f = frame("Where does a CNN look?",
                  "Grad-CAM: weigh each of the last layer's 512 maps by how much it raised "
                  "one class's score, and add them up.")
        f.image(photo, 24, 104, 300, 300)
        f.text(24, 414, "the photograph", 12.5, "mono", QUIET)
        f.image(overlay(photo, cams[k]), 360, 104, 300, 300)
        f.text(360, 414, 'what counted for "%s"' % names[k], 12.5, "monob", FLAG)
        f.text(700, 130, "p = %.2f" % top_p[k], 16, "monob", INK)
        f.text(700, 160, "brighter orange:", 13.5, "serif", QUIET)
        f.text(700, 180, "that pixel pushed this", 13.5, "serif", QUIET)
        f.text(700, 200, "class's score up", 13.5, "serif", QUIET)
        f.text(700, 240, "dark outline:", 13.5, "serif", QUIET)
        f.text(700, 260, "the hottest 20%, the", 13.5, "serif", QUIET)
        f.text(700, 280, "region the test blurs", 13.5, "serif", QUIET)
        if k == 0:
            f.text(24, 452, "For the heron, %.0f%% of the hot region is one blob on the bird, "
                   "with a smaller patch in the leaves at top left." % (100 * blobs[0][1]),
                   15.5, "serif", INK)
            f.text(24, 476, "That is the picture everyone shows - and it is only a hypothesis "
                   "until it is tested.", 15.5, "serif", QUIET)
        else:
            f.text(24, 452, "For the hippopotamus it is one wide blob over the animal, the bird "
                   "and the water between them.", 15.5, "serif", INK)
            f.text(24, 476, "Is that evidence, or just where the gradient happened to land?",
                   15.5, "serif", QUIET)
        frames.append(f)

    # ---- 4. the test
    f = frame("Is the heatmap right? Test it",
              "Blur the hottest 20% of the picture and score it again. Then blur 24 random "
              "squares of the same size, and compare.")
    for k in range(2):
        base, hot, rand, sd = checks[k]
        y0 = 118 + k * 150
        f.text(24, y0, names[k], 15, "bold", INK)
        rows = [("as shown", base, blend(WHITE, MARK, .55)),
                ("hot 20% blurred", hot, blend(WHITE, FLAG, .70)),
                ("random 20% blurred", rand, blend(WHITE, QUIET, .45))]
        for j, (lab, v, col) in enumerate(rows):
            y = y0 + 30 + j * 32
            f.text(60, y, lab, 13.5, "mono", INK)
            f.rect(280, y, 280 + 1700 * v, y + 20, fill=col)
            f.text(280 + 1700 * v + 10, y + 1, "%.3f" % v, 13.5, "monob", INK)
        passed = (base - hot) > (base - rand)
        f.text(760, y0 + 62, "passes" if passed else "fails", 17, "monob",
               GREEN if passed else FLAG)
    h_base, h_hot, h_rand, _ = checks[0]
    p_base, p_hot, p_rand, _ = checks[1]
    assert (h_base - h_hot) > (h_base - h_rand), "the heron map should pass the occlusion test"
    f.text(24, 434, "Heron: blurring the hot region takes it from %.2f to %.3f; random regions only "
           "to %.3f. The map points at real evidence." % (h_base, h_hot, h_rand), 15.5, "serif", INK)
    f.text(24, 460, "Hippopotamus: the hot region leaves %.3f, but random blurs leave %.3f - that "
           "guess collapses whatever you cover," % (p_hot, p_rand), 15.5, "serif", INK)
    f.text(24, 484, "so its map tells you almost nothing. A heatmap is a hypothesis: test it "
           "before you believe it.", 15.5, "serif", INK)
    f.text(24, 516, "a real ResNet18 (11,689,512 weights, torchvision's ImageNet release) and a "
           "measured occlusion test", 12.5, "mono", GREEN)
    frames.append(f)
    D.save_gif(frames, os.path.join(out, "gradcam.gif"), ms=3600, hold_last=5000)
    return checks


def main(out):
    checks = gif_gradcam(out)
    print("gradcam: heron %.3f -> hot %.3f / random %.3f | hippo %.3f -> hot %.3f / random %.3f"
          % tuple(np.r_[checks[0][:3], checks[1][:3]]))


if __name__ == "__main__":
    main(os.path.join(HERE, "images"))
